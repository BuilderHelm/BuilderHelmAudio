#!/usr/bin/env python3
# Reproducible BuilderHelmAudio converter for NVIDIA Nemotron 3 Diarization.
# Upstream model: nvidia/Nemotron-3-Diarization (OpenMDW-1.1).
"""Convert NVIDIA Nemotron 3 Diarization (safetensors) to Core ML:
- All 5 monolithic/v2 FP16 presets (offline, fast128, fast32, fast, low)
- Both split-graph W8A8 ANE presets (c128_split_w8a8, s32_split_w8a8)
- Both root binary assets (learnable_sil_emb.bin, pre_encode_proj_t.bin)
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from CoreMLKit import (  # noqa: E402
    CONVERSION_REPOSITORY,
    compile_mlpackage,
    ensure_xcode_developer_dir,
    git_revision,
    predict_mlpackage_isolated,
    print_swift_manifest,
    quantize_w8a8_mlpackage_isolated,
    save_mlpackage,
    sha256_file,
    verify_sha256,
    write_provenance,
)

UPSTREAM_REPOSITORY = "nvidia/Nemotron-3-Diarization"
UPSTREAM_REVISION_DEFAULT = "52a432672732425e4c19765b9fec9b5810e6f4ba"
UPSTREAM_WEIGHTS_SHA256 = "c074d86335b3b794f8fa5edc25594558f128bdb3914d27806a3a5a2e44963cb6"
UPSTREAM_CONFIG_SHA256 = "dd795ec07ffa09acf18d231aa3fa8642aa5c521760953754e02559a7413b6873"
SILENCE_EMB_SHA256 = "d4417b3c0eabdf7c47032fac2b5b5a7ee83d819a6ddda8fd8eaf74e2b5cc4ac7"
PRE_ENCODE_PROJ_T_SHA256 = "eb15b89e7af9813331a7d8db02e83e30bf97463d272c748e72086bafd4e81c60"
COREML_LICENSE = "OpenMDW-1.1"


@dataclass(frozen=True)
class MonolithicPreset:
    name: str
    spkcache_len: int
    fifo_len: int
    chunk_len: int
    right_context: int

    @property
    def chunk_enc_frames(self) -> int:
        return self.chunk_len + self.right_context

    @property
    def chunk_mel_frames(self) -> int:
        return self.chunk_enc_frames * 8

    @property
    def packed_frames(self) -> int:
        return self.spkcache_len + self.fifo_len + self.chunk_enc_frames

    @property
    def bundle_stem(self) -> str:
        return f"Nemotron3Diarizer_{self.name}"


@dataclass(frozen=True)
class SplitPreset:
    name: str
    spkcache_len: int
    fifo_len: int
    chunk_len: int
    right_context: int

    @property
    def chunk_enc_frames(self) -> int:
        return self.chunk_len + self.right_context

    @property
    def packed_frames(self) -> int:
        return self.spkcache_len + self.fifo_len + self.chunk_enc_frames

    @property
    def bundle_stem(self) -> str:
        return f"Nemotron3Diarizer_{self.name}_split_w8a8"


MONOLITHIC_PRESETS: dict[str, MonolithicPreset] = {
    "offline": MonolithicPreset("offline", spkcache_len=264, fifo_len=40, chunk_len=340, right_context=40),
    "fast128": MonolithicPreset("fast128", spkcache_len=264, fifo_len=40, chunk_len=128, right_context=4),
    "fast32": MonolithicPreset("fast32", spkcache_len=264, fifo_len=40, chunk_len=32, right_context=4),
    "fast": MonolithicPreset("fast", spkcache_len=264, fifo_len=40, chunk_len=9, right_context=4),
    "low": MonolithicPreset("low", spkcache_len=264, fifo_len=264, chunk_len=9, right_context=4),
}

SPLIT_W8A8_PRESETS: dict[str, SplitPreset] = {
    "c128": SplitPreset("c128", spkcache_len=264, fifo_len=40, chunk_len=128, right_context=4),
    "s32": SplitPreset("s32", spkcache_len=264, fifo_len=40, chunk_len=32, right_context=4),
}


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat([-x[..., half:], x[..., :half]], dim=-1)


class RoPEAttention(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = 1.0 / math.sqrt(self.head_dim)
        self.w_qkv = nn.Linear(hidden_size, hidden_size * 3, bias=False)
        self.out_proj = nn.Linear(hidden_size, hidden_size, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.shape
        qkv = self.w_qkv(x).reshape(bsz, seq_len, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        q = q * cos + rotate_half(q) * sin
        k = k * cos + rotate_half(k) * sin

        scores = torch.matmul(q, k.transpose(-2, -1)) * self.scale + block_mask
        attn = torch.softmax(scores, dim=-1)
        out = torch.matmul(attn, v).transpose(1, 2).reshape(bsz, seq_len, self.hidden_size)
        return self.out_proj(out)


class TransformerBlock(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, intermediate_size: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size, eps=1e-5)
        self.attn = RoPEAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size, eps=1e-5)
        self.fc1 = nn.Linear(hidden_size, intermediate_size, bias=True)
        self.fc2 = nn.Linear(intermediate_size, hidden_size, bias=True)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        block_mask: torch.Tensor,
    ) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin, block_mask)
        h = self.norm2(x)
        x = x + self.fc2(F.gelu(self.fc1(h), approximate="none"))
        return x


class Nemotron3Backbone(nn.Module):
    """Shared Nemotron 3 Diarization weights (pre-encode, 31-layer RoPE Transformer, 10ms upsampling head)."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        acfg = cfg["audio_config"]
        hcfg = cfg["head_config"]

        self.hidden_size = int(acfg["hidden_size"])
        self.num_heads = int(acfg["num_attention_heads"])
        self.head_dim = self.hidden_size // self.num_heads
        self.num_layers = int(acfg["num_hidden_layers"])
        self.intermediate_size = int(acfg["intermediate_size"])
        self.num_mel_bins = int(acfg["num_mel_bins"])
        self.subsampling = int(acfg["subsampling_factor"])
        self.rope_theta = float(acfg["rope_parameters"]["rope_theta"])
        self.head_hidden = int(hcfg["hidden_size"])
        self.num_speakers = int(hcfg["num_speakers"])

        self.pre_encode_proj = nn.Linear(self.subsampling * self.num_mel_bins, self.hidden_size, bias=False)
        self.embed_norm = nn.LayerNorm(self.hidden_size, eps=1e-5)
        self.layers = nn.ModuleList(
            [
                TransformerBlock(self.hidden_size, self.num_heads, self.intermediate_size)
                for _ in range(self.num_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(self.hidden_size, eps=1e-5)

        self.encoder_proj = nn.Linear(self.hidden_size, self.head_hidden, bias=True)
        self.subpixel_upsample = nn.Conv1d(
            self.head_hidden, self.head_hidden * self.subsampling, kernel_size=3, padding=1, bias=True
        )
        self.first_hidden_to_hidden = nn.Linear(self.head_hidden, self.head_hidden, bias=True)
        self.single_hidden_to_spks = nn.Linear(self.head_hidden, self.num_speakers, bias=True)

    def load_from_safetensors(self, weights_path: Path) -> tuple[bytes, bytes]:
        with safe_open(str(weights_path), framework="pt", device="cpu") as f:
            proj_w = f.get_tensor("model.audio_tower.embedder.projection.weight")
            self.pre_encode_proj.weight.data.copy_(proj_w)
            self.embed_norm.weight.data.copy_(f.get_tensor("model.audio_tower.input_layer_norm.weight"))
            self.embed_norm.bias.data.copy_(f.get_tensor("model.audio_tower.input_layer_norm.bias"))

            for i, layer in enumerate(self.layers):
                p = f"model.audio_tower.layers.{i}"
                layer.norm1.weight.data.copy_(f.get_tensor(f"{p}.layer_norm1.weight"))
                layer.norm1.bias.data.copy_(f.get_tensor(f"{p}.layer_norm1.bias"))
                q_w = f.get_tensor(f"{p}.self_attn.q_proj.weight")
                k_w = f.get_tensor(f"{p}.self_attn.k_proj.weight")
                v_w = f.get_tensor(f"{p}.self_attn.v_proj.weight")
                layer.attn.w_qkv.weight.data.copy_(torch.cat([q_w, k_w, v_w], dim=0))
                layer.attn.out_proj.weight.data.copy_(f.get_tensor(f"{p}.self_attn.o_proj.weight"))
                layer.attn.out_proj.bias.data.copy_(f.get_tensor(f"{p}.self_attn.o_proj.bias"))
                layer.norm2.weight.data.copy_(f.get_tensor(f"{p}.layer_norm2.weight"))
                layer.norm2.bias.data.copy_(f.get_tensor(f"{p}.layer_norm2.bias"))
                layer.fc1.weight.data.copy_(f.get_tensor(f"{p}.mlp.fc1.weight"))
                layer.fc1.bias.data.copy_(f.get_tensor(f"{p}.mlp.fc1.bias"))
                layer.fc2.weight.data.copy_(f.get_tensor(f"{p}.mlp.fc2.weight"))
                layer.fc2.bias.data.copy_(f.get_tensor(f"{p}.mlp.fc2.bias"))

            self.final_norm.weight.data.copy_(f.get_tensor("model.audio_tower.layer_norm.weight"))
            self.final_norm.bias.data.copy_(f.get_tensor("model.audio_tower.layer_norm.bias"))

            self.encoder_proj.weight.data.copy_(f.get_tensor("model.proj.weight"))
            self.encoder_proj.bias.data.copy_(f.get_tensor("model.proj.bias"))
            self.subpixel_upsample.weight.data.copy_(f.get_tensor("model.upsampler.conv.weight"))
            self.subpixel_upsample.bias.data.copy_(f.get_tensor("model.upsampler.conv.bias"))
            self.first_hidden_to_hidden.weight.data.copy_(f.get_tensor("classifier.dense.weight"))
            self.first_hidden_to_hidden.bias.data.copy_(f.get_tensor("classifier.dense.bias"))
            self.single_hidden_to_spks.weight.data.copy_(f.get_tensor("classifier.out_proj.weight"))
            self.single_hidden_to_spks.bias.data.copy_(f.get_tensor("classifier.out_proj.bias"))

            sil = f.get_tensor("silence_embeds").to(dtype=torch.float32).contiguous()
            proj_t = proj_w.transpose(0, 1).to(dtype=torch.float32).contiguous()  # [1024, 512] row-major
            return sil.numpy().tobytes(), proj_t.numpy().tobytes()

    def build_rope_tables(self, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(seq_len, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().unsqueeze(0).unsqueeze(0), emb.sin().unsqueeze(0).unsqueeze(0)

    def forward_transformer_and_head(
        self,
        x: torch.Tensor,
        rope_cos: torch.Tensor,
        rope_sin: torch.Tensor,
        block_mask: torch.Tensor,
        output_mask_80ms: torch.Tensor,
        packed_frames: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.embed_norm(x)
        for layer in self.layers:
            x = layer(x, rope_cos, rope_sin, block_mask)
        x = self.final_norm(x)

        x = self.encoder_proj(x)
        x = self.subpixel_upsample(x.transpose(1, 2))
        x = x.transpose(1, 2).reshape(1, packed_frames * self.subsampling, self.head_hidden)
        x = F.relu(x)
        x = F.relu(self.first_hidden_to_hidden(x))
        probs_10ms = torch.sigmoid(self.single_hidden_to_spks(x))

        # Expand [1, T, 1] -> [1, T*8, 1]
        mask_10ms = output_mask_80ms.repeat(1, 1, self.subsampling).reshape(1, packed_frames * self.subsampling, 1)
        speaker_preds_10ms = probs_10ms * mask_10ms.to(dtype=probs_10ms.dtype)

        speaker_preds = F.avg_pool1d(
            speaker_preds_10ms.transpose(1, 2),
            kernel_size=self.subsampling,
            stride=self.subsampling,
            ceil_mode=True,
        ).transpose(1, 2)
        return speaker_preds, speaker_preds_10ms


class Nemotron3MonolithicWrapper(nn.Module):
    """Monolithic v2 Core ML module (pre-encode + gather-free packing + 31-layer Transformer + 10ms head)."""

    def __init__(self, backbone: Nemotron3Backbone, preset: MonolithicPreset) -> None:
        super().__init__()
        self.backbone = backbone
        self.spkcache_len = preset.spkcache_len
        self.fifo_len = preset.fifo_len
        self.chunk_enc_frames = preset.chunk_enc_frames
        self.packed_frames = preset.packed_frames
        self.subsampling = backbone.subsampling
        self.num_mel_bins = backbone.num_mel_bins

        cos, sin = backbone.build_rope_tables(self.packed_frames)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)
        self.register_buffer("out_pos", torch.arange(self.packed_frames, dtype=torch.int32))
        self.register_buffer("grid_pos", torch.arange(self.packed_frames, dtype=torch.int32).unsqueeze(0))

    def forward(
        self,
        chunk: torch.Tensor,
        chunk_lengths: torch.Tensor,
        spkcache: torch.Tensor,
        spkcache_lengths: torch.Tensor,
        fifo: torch.Tensor,
        fifo_lengths: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        chunk_stacked = chunk.reshape(1, self.chunk_enc_frames, self.subsampling * self.num_mel_bins)
        chunk_pre_encode_embs = self.backbone.pre_encode_proj(chunk_stacked)
        chunk_pre_encode_lengths = torch.div(
            chunk_lengths + (self.subsampling - 1), self.subsampling, rounding_mode="floor"
        ).to(dtype=torch.int32)

        full_concat = torch.cat([spkcache, fifo, chunk_pre_encode_embs], dim=1)
        spk_plus_fifo = spkcache_lengths + fifo_lengths
        total_length = spk_plus_fifo + chunk_pre_encode_lengths

        in_seg1_or_2 = (self.out_pos >= spkcache_lengths).to(dtype=torch.int32)
        in_seg2 = (self.out_pos >= spk_plus_fifo).to(dtype=torch.int32)
        offset = in_seg1_or_2 * (self.spkcache_len - spkcache_lengths) + in_seg2 * (self.fifo_len - fifo_lengths)
        src_idx = torch.clamp(self.out_pos + offset, 0, self.packed_frames - 1)

        valid = (self.out_pos < total_length).to(dtype=full_concat.dtype)
        select = (src_idx.unsqueeze(-1) == self.grid_pos).to(dtype=full_concat.dtype) * valid.unsqueeze(-1)
        x = torch.matmul(select.unsqueeze(0), full_concat)

        total_len_2d = total_length.unsqueeze(1)
        pad = (self.grid_pos >= total_len_2d).to(dtype=x.dtype).reshape(1, 1, 1, self.packed_frames)
        block_mask = pad * (-30000.0)
        output_mask_80ms = (self.grid_pos < total_len_2d).unsqueeze(-1).to(dtype=x.dtype)

        speaker_preds, speaker_preds_10ms = self.backbone.forward_transformer_and_head(
            x, self.rope_cos, self.rope_sin, block_mask, output_mask_80ms, self.packed_frames
        )
        return speaker_preds, chunk_pre_encode_embs, chunk_pre_encode_lengths, speaker_preds_10ms


class Nemotron3SplitWrapper(nn.Module):
    """Pure-FP split-graph Core ML module (100% ANE-resident; host runs pre_encode_proj_t + packing)."""

    def __init__(self, backbone: Nemotron3Backbone, preset: SplitPreset) -> None:
        super().__init__()
        self.backbone = backbone
        self.packed_frames = preset.packed_frames
        cos, sin = backbone.build_rope_tables(self.packed_frames)
        self.register_buffer("rope_cos", cos)
        self.register_buffer("rope_sin", sin)

    def forward(
        self,
        packed: torch.Tensor,
        attn_bias: torch.Tensor,
        output_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.backbone.forward_transformer_and_head(
            packed, self.rope_cos, self.rope_sin, attn_bias, output_mask, self.packed_frames
        )


def compute_log_mel_from_wav(wav_path: Path, max_seconds: float = 240.0) -> np.ndarray:
    """Compute exact NeMo 128-bin Slaney log-mel features (10ms hop, 25ms Hann, 512 FFT) for W8A8 calibration."""
    import librosa

    with wave.open(str(wav_path), "rb") as wf:
        sr = wf.getframerate()
        nch = wf.getnchannels()
        nframes = min(wf.getnframes(), int(sr * max_seconds))
        raw = wf.readframes(nframes)
    pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if nch > 1:
        pcm = pcm.reshape(-1, nch).mean(axis=1)
    pcm = np.concatenate([pcm[:1], pcm[1:] - 0.97 * pcm[:-1]])
    x = torch.from_numpy(pcm).unsqueeze(0)
    win = torch.hann_window(400)
    spec = torch.stft(x, n_fft=512, hop_length=160, win_length=400, window=win, center=True, return_complex=True)
    power = (spec.real ** 2 + spec.imag ** 2)[0]  # [257, T]
    fb = librosa.filters.mel(sr=16000, n_fft=512, n_mels=128, fmin=0.0, fmax=8000.0, norm="slaney").astype(np.float32)
    mel = torch.from_numpy(fb) @ power
    return torch.log(mel + 2.0 ** -24).transpose(0, 1).numpy()  # [T, 128]


def build_split_calibration_samples(
    backbone: Nemotron3Backbone,
    sil_emb: np.ndarray,
    preset: SplitPreset,
    calib_wav: Path | None,
    num_samples: int = 8,
) -> list[dict[str, np.ndarray]]:
    """Build dense active-speech (packed, attn_bias, output_mask) calibration samples for W8A8 quantization."""
    t = preset.packed_frames
    d = backbone.hidden_size
    samples: list[dict[str, np.ndarray]] = []

    projected_frames: np.ndarray | None = None
    if calib_wav is not None and calib_wav.is_file():
        # Read up to 10 minutes so calibration covers active multi-speaker discussion (not just opening silence)
        log_mel = compute_log_mel_from_wav(calib_wav, max_seconds=600.0)
        n_enc = len(log_mel) // 8
        mel_trim = log_mel[: n_enc * 8].reshape(n_enc, 1024)
        with torch.no_grad():
            projected_frames = backbone.pre_encode_proj(torch.from_numpy(mel_trim)).numpy()

    rng = np.random.default_rng(1234)
    # Keep packed buffers mostly full (0.75..1.0) so percentile activation calibration sees real active speaker probs
    fill_fractions = np.linspace(0.75, 1.0, num_samples)

    # Start past opening silence (~100s = 1250 enc frames) if the recording is long enough
    min_start = 1250 if (projected_frames is not None and len(projected_frames) > 1250 + t + num_samples) else 0

    for idx, frac in enumerate(fill_fractions):
        valid_len = max(preset.chunk_enc_frames, min(t, int(round(t * frac))))
        packed = np.zeros((1, t, d), dtype=np.float32)
        if projected_frames is not None and len(projected_frames) >= min_start + valid_len:
            span = max(1, len(projected_frames) - min_start - valid_len)
            start = min_start + (idx * span) // max(1, num_samples - 1)
            seg = projected_frames[start : start + valid_len].copy()
            packed[0, :valid_len] = seg
        else:
            packed[0, :valid_len] = rng.standard_normal((valid_len, d)).astype(np.float32) * 0.4

        attn_bias = np.zeros((1, 1, 1, t), dtype=np.float32)
        output_mask = np.zeros((1, t, 1), dtype=np.float32)
        output_mask[0, :valid_len, 0] = 1.0
        if valid_len < t:
            attn_bias[0, 0, 0, valid_len:] = -30000.0
        samples.append({"packed": packed, "attn_bias": attn_bias, "output_mask": output_mask})

    return samples


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src-dir", type=Path, required=True, help="Directory with config.json and model.safetensors")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument(
        "--monolithic",
        default="offline,fast128,fast32,fast,low",
        help="Comma-separated monolithic/v2 presets (or 'none')",
    )
    parser.add_argument(
        "--split-w8a8",
        default="c128,s32",
        help="Comma-separated split W8A8 ANE presets (or 'none')",
    )
    parser.add_argument("--calib-wav", type=Path, default=None, help="16kHz WAV for W8A8 activation calibration")
    parser.add_argument("--keep-existing", action="store_true", help="Keep existing bundles in --release-dir")
    parser.add_argument("--upstream-revision", default=UPSTREAM_REVISION_DEFAULT)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    ensure_xcode_developer_dir()

    mono_names = [] if args.monolithic.lower() == "none" else [x.strip() for x in args.monolithic.split(",") if x.strip()]
    split_names = [] if args.split_w8a8.lower() == "none" else [x.strip() for x in args.split_w8a8.split(",") if x.strip()]
    for n in mono_names:
        if n not in MONOLITHIC_PRESETS:
            raise ValueError(f"Unknown monolithic preset '{n}'. Choose from: {list(MONOLITHIC_PRESETS.keys())}")
    for n in split_names:
        if n not in SPLIT_W8A8_PRESETS:
            raise ValueError(f"Unknown split W8A8 preset '{n}'. Choose from: {list(SPLIT_W8A8_PRESETS.keys())}")

    src_dir = args.src_dir.resolve()
    config_path = src_dir / "config.json"
    weights_path = src_dir / "model.safetensors"
    cfg_size, cfg_sha = verify_sha256(config_path, UPSTREAM_CONFIG_SHA256)
    w_size, w_sha = verify_sha256(weights_path, UPSTREAM_WEIGHTS_SHA256)
    print(f"Verified upstream Nemotron-3-Diarization weights ({w_size:,} bytes, sha256={w_sha[:16]}...)")

    repo_root = Path(__file__).resolve().parents[2]
    conversion_revision = git_revision(repo_root, allow_dirty=args.allow_dirty)

    work_dir = args.work_dir.resolve()
    release_dir = args.release_dir.resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if release_dir.exists() and not args.keep_existing:
        shutil.rmtree(release_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    release_dir.mkdir(parents=True, exist_ok=True)
    mono_compiled_dir = release_dir / "monolithic" / "v2"
    split_compiled_dir = release_dir / "split"
    mlpkg_dir = release_dir / "mlpackages"
    mono_compiled_dir.mkdir(parents=True, exist_ok=True)
    split_compiled_dir.mkdir(parents=True, exist_ok=True)
    mlpkg_dir.mkdir(parents=True, exist_ok=True)

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    backbone = Nemotron3Backbone(cfg).eval()
    sil_bytes, proj_t_bytes = backbone.load_from_safetensors(weights_path)

    sil_path = release_dir / "learnable_sil_emb.bin"
    sil_path.write_bytes(sil_bytes)
    sil_sha = sha256_file(sil_path)
    assert sil_sha == SILENCE_EMB_SHA256, f"silence_embeds SHA mismatch: {sil_sha}"
    print(f"Wrote {sil_path.name} ({len(sil_bytes):,} bytes, sha256={sil_sha[:16]}...)")

    proj_t_path = release_dir / "pre_encode_proj_t.bin"
    proj_t_path.write_bytes(proj_t_bytes)
    proj_t_sha = sha256_file(proj_t_path)
    assert proj_t_sha == PRE_ENCODE_PROJ_T_SHA256, f"pre_encode_proj_t SHA mismatch: {proj_t_sha}"
    print(f"Wrote {proj_t_path.name} ({len(proj_t_bytes):,} bytes, sha256={proj_t_sha[:16]}...)")

    sil_emb_np = np.frombuffer(sil_bytes, dtype=np.float32).copy()

    user_meta = {
        "com.builderhelm.source_repository": UPSTREAM_REPOSITORY,
        "com.builderhelm.source_revision": args.upstream_revision,
        "com.builderhelm.source_files": json.dumps({"config.json": cfg_sha, "model.safetensors": w_sha}, sort_keys=True),
        "com.builderhelm.conversion_repository": CONVERSION_REPOSITORY,
        "com.builderhelm.conversion_revision": conversion_revision,
    }

    # Phase 1: Trace & convert ALL PyTorch graphs BEFORE invoking Core ML .predict() / W8A8 calibration
    pending_mono = []
    for name in mono_names:
        preset = MONOLITHIC_PRESETS[name]
        print(f"\n[Monolithic v2] Tracing & converting {preset.bundle_stem} (mel={preset.chunk_mel_frames}, packed={preset.packed_frames})...")
        wrapper = Nemotron3MonolithicWrapper(backbone, preset).eval()
        torch.manual_seed(42)
        ex_chunk = torch.randn(1, preset.chunk_mel_frames, 128, dtype=torch.float32)
        ex_chunk_len = torch.tensor([preset.chunk_mel_frames], dtype=torch.int32)
        ex_spk = torch.randn(1, preset.spkcache_len, 512, dtype=torch.float32) * 0.1
        ex_spk_len = torch.tensor([min(120, preset.spkcache_len)], dtype=torch.int32)
        ex_fifo = torch.randn(1, preset.fifo_len, 512, dtype=torch.float32) * 0.1
        ex_fifo_len = torch.tensor([min(40, preset.fifo_len)], dtype=torch.int32)

        with torch.no_grad():
            pt_out = wrapper(ex_chunk, ex_chunk_len, ex_spk, ex_spk_len, ex_fifo, ex_fifo_len)
            traced = torch.jit.trace(
                wrapper, (ex_chunk, ex_chunk_len, ex_spk, ex_spk_len, ex_fifo, ex_fifo_len), strict=False
            ).eval()

        mlmodel = ct.convert(
            traced,
            convert_to="mlprogram",
            inputs=[
                ct.TensorType(name="chunk", shape=(1, preset.chunk_mel_frames, 128), dtype=np.float16),
                ct.TensorType(name="chunk_lengths", shape=(1,), dtype=np.int32),
                ct.TensorType(name="spkcache", shape=(1, preset.spkcache_len, 512), dtype=np.float16),
                ct.TensorType(name="spkcache_lengths", shape=(1,), dtype=np.int32),
                ct.TensorType(name="fifo", shape=(1, preset.fifo_len, 512), dtype=np.float16),
                ct.TensorType(name="fifo_lengths", shape=(1,), dtype=np.int32),
            ],
            outputs=[
                ct.TensorType(name="speaker_preds", dtype=np.float16),
                ct.TensorType(name="chunk_pre_encode_embs", dtype=np.float16),
                ct.TensorType(name="chunk_pre_encode_lengths", dtype=np.int32),
                ct.TensorType(name="speaker_preds_10ms", dtype=np.float16),
            ],
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.iOS17,
            compute_precision=ct.precision.FLOAT16,
        )
        mlpkg = save_mlpackage(
            mlmodel,
            mlpkg_dir / "monolithic" / f"{preset.bundle_stem}.mlpackage",
            license_name=COREML_LICENSE,
            version=f"nemotron-3-diarization-{preset.name}",
            description=f"NVIDIA Nemotron 3 Diarization ({preset.name} monolithic/v2 FP16 preset)",
            metadata=user_meta,
        )
        pending_mono.append(
            (
                preset,
                mlmodel,
                mlpkg,
                {
                    "chunk": ex_chunk.numpy().astype(np.float16),
                    "chunk_lengths": ex_chunk_len.numpy(),
                    "spkcache": ex_spk.numpy().astype(np.float16),
                    "spkcache_lengths": ex_spk_len.numpy(),
                    "fifo": ex_fifo.numpy().astype(np.float16),
                    "fifo_lengths": ex_fifo_len.numpy(),
                },
                [t.numpy() for t in pt_out],
            )
        )

    pending_split = []
    for name in split_names:
        preset = SPLIT_W8A8_PRESETS[name]
        t = preset.packed_frames
        print(f"\n[Split W8A8] Tracing & converting FP16 base for {preset.bundle_stem} (packed={t})...")
        wrapper = Nemotron3SplitWrapper(backbone, preset).eval()
        calib_samples = build_split_calibration_samples(backbone, sil_emb_np, preset, args.calib_wav, num_samples=8)
        ex = calib_samples[len(calib_samples) // 2]
        ex_packed = torch.from_numpy(ex["packed"])
        ex_bias = torch.from_numpy(ex["attn_bias"])
        ex_mask = torch.from_numpy(ex["output_mask"])

        with torch.no_grad():
            pt_out = wrapper(ex_packed, ex_bias, ex_mask)
            max_prob = float(pt_out[0].max().item())
            print(f"  [{preset.name}] Calibration probe max speaker prob = {max_prob:.4f}")
            assert max_prob > 0.85, f"Calibration input looks like silence (max_prob={max_prob:.4f}); pass speech WAV!"
            traced = torch.jit.trace(wrapper, (ex_packed, ex_bias, ex_mask), strict=False).eval()

        fp16_model = ct.convert(
            traced,
            convert_to="mlprogram",
            inputs=[
                ct.TensorType(name="packed", shape=(1, t, 512), dtype=np.float32),
                ct.TensorType(name="attn_bias", shape=(1, 1, 1, t), dtype=np.float32),
                ct.TensorType(name="output_mask", shape=(1, t, 1), dtype=np.float32),
            ],
            outputs=[
                ct.TensorType(name="speaker_preds", dtype=np.float32),
                ct.TensorType(name="speaker_preds_10ms", dtype=np.float32),
            ],
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.iOS17,
            compute_precision=ct.precision.FLOAT16,
        )
        fp16_pkg = save_mlpackage(
            fp16_model,
            work_dir / "split_fp16" / f"{preset.bundle_stem}_fp16.mlpackage",
            license_name=COREML_LICENSE,
            version=f"nemotron-3-diarization-{preset.name}-split-fp16",
            description=f"NVIDIA Nemotron 3 Diarization ({preset.name} split-graph FP16 base)",
            metadata=user_meta,
        )
        pending_split.append((preset, fp16_pkg, calib_samples, ex, [o.numpy() for o in pt_out]))

    # Phase 2: Isolated parity verification + W8A8 quantization (child processes avoid macOS pybind11/GCD GIL issues)
    parity_report: dict[str, dict] = {}
    to_compile: list[tuple[Path, Path]] = []

    print("\n=== Verifying monolithic/v2 presets ===")
    for preset, _mlmodel, mlpkg, cm_in, pt_np in pending_mono:
        cm_out = predict_mlpackage_isolated(mlpkg, cm_in)
        preds_diff = float(np.max(np.abs(cm_out["speaker_preds"].astype(np.float32) - pt_np[0])))
        embs_diff = float(np.max(np.abs(cm_out["chunk_pre_encode_embs"].astype(np.float32) - pt_np[1])))
        hires_diff = float(np.max(np.abs(cm_out["speaker_preds_10ms"].astype(np.float32) - pt_np[3])))
        len_match = int(cm_out["chunk_pre_encode_lengths"].item()) == int(pt_np[2].item())
        print(
            f"  [{preset.name:8s}] preds_diff={preds_diff:.6f} hires_diff={hires_diff:.6f} "
            f"embs_diff={embs_diff:.6f} len_match={len_match}"
        )
        assert len_match, f"chunk_pre_encode_lengths mismatch for {preset.name}"
        assert preds_diff < 5e-3, f"Excessive preds_diff {preds_diff} for {preset.name}"
        to_compile.append((mlpkg, mono_compiled_dir))
        parity_report[f"monolithic/{preset.name}"] = {
            "speaker_preds_max_abs_diff": preds_diff,
            "speaker_preds_10ms_max_abs_diff": hires_diff,
            "chunk_pre_encode_embs_max_abs_diff": embs_diff,
            "chunk_pre_encode_lengths_match": len_match,
        }

    print("\n=== Quantizing (W8A8) & verifying split presets ===")
    for preset, fp16_pkg, calib_samples, ex, pt_np in pending_split:
        print(f"  [{preset.name}] Applying W8A8 linear weight + activation quantization ({len(calib_samples)} calib samples)...")
        out_split_pkg = mlpkg_dir / "split" / f"{preset.bundle_stem}.mlpackage"
        if out_split_pkg.exists():
            shutil.rmtree(out_split_pkg)
        mlpkg = quantize_w8a8_mlpackage_isolated(
            fp16_pkg,
            out_split_pkg,
            calib_samples,
            license_name=COREML_LICENSE,
            version=f"nemotron-3-diarization-{preset.name}-split-w8a8",
            description=f"NVIDIA Nemotron 3 Diarization ({preset.name} split-graph W8A8 ANE preset)",
            metadata=user_meta,
            weight_mode="linear",
            act_op_types=("linear", "conv"),
        )
        cm_out = predict_mlpackage_isolated(mlpkg, ex)
        preds_diff = float(np.max(np.abs(cm_out["speaker_preds"] - pt_np[0])))
        hires_diff = float(np.max(np.abs(cm_out["speaker_preds_10ms"] - pt_np[1])))
        agree = float(np.mean((cm_out["speaker_preds"] > 0.5) == (pt_np[0] > 0.5)) * 100.0)
        print(f"  [{preset.name:8s} split-w8a8] preds_diff={preds_diff:.6f} hires_diff={hires_diff:.6f} 0.5-agree={agree:.3f}%")
        to_compile.append((mlpkg, split_compiled_dir))
        parity_report[f"split/{preset.name}_w8a8"] = {
            "speaker_preds_max_abs_diff": preds_diff,
            "speaker_preds_10ms_max_abs_diff": hires_diff,
            "threshold_0_5_agreement_pct": agree,
        }

    # Phase 3: Compile all .mlpackage bundles via coremlcompiler
    print("\n=== Compiling .mlpackage -> .mlmodelc ===")
    for mlpkg, out_dir in to_compile:
        target_compiled = out_dir / mlpkg.name.replace(".mlpackage", ".mlmodelc")
        if target_compiled.exists():
            shutil.rmtree(target_compiled)
        compile_mlpackage(mlpkg, out_dir)

    # Write NOTICE.md and README.md
    (release_dir / "NOTICE.md").write_text(
        "# Attribution & License Notice\n\n"
        "This Core ML model bundle is derived from:\n\n"
        f"- **Upstream model:** `{UPSTREAM_REPOSITORY}` (revision `{args.upstream_revision}`)\n"
        "- **Upstream license:** OpenMDW-1.1\n"
        "- **Upstream authors:** NVIDIA Corporation\n"
        "- **Conversion pipeline:** BuilderHelmAudio `Scripts/Nemotron3`\n",
        encoding="utf-8",
    )
    (release_dir / "README.md").write_text(
        "---\n"
        "license: openmdw-1.1\n"
        "tags:\n"
        "  - coreml\n"
        "  - speaker-diarization\n"
        "  - nemotron\n"
        "  - sortformer\n"
        "  - builderhelm\n"
        "---\n\n"
        "# BuilderHelm Nemotron 3 Diarization (Core ML)\n\n"
        f"Core ML conversion of [`{UPSTREAM_REPOSITORY}`](https://huggingface.co/{UPSTREAM_REPOSITORY}) "
        f"pinned to revision `{args.upstream_revision}` for BuilderHelmAudio.\n\n"
        "## Included Presets\n\n"
        "- `monolithic/v2/`: `offline`, `fast128`, `fast32`, `fast`, `low` (FP16 gather-free v2)\n"
        "- `split/`: `Nemotron3Diarizer_c128_split_w8a8.mlmodelc`, `Nemotron3Diarizer_s32_split_w8a8.mlmodelc` (100% ANE-resident W8A8, ~95 MB)\n"
        "- `learnable_sil_emb.bin` — 512-dim Float32 silence embedding (2,048 bytes)\n"
        "- `pre_encode_proj_t.bin` — `[1024, 512]` Float32 pre-encode projection matrix for split-graph presets (2.00 MB)\n"
        "- `provenance.json` — full SHA-256 input & output manifest\n",
        encoding="utf-8",
    )

    _, artifacts = write_provenance(
        release_dir,
        license_name=COREML_LICENSE,
        source_repository=UPSTREAM_REPOSITORY,
        source_revision=args.upstream_revision,
        source_files=[
            {"path": "config.json", "size": cfg_size, "sha256": cfg_sha},
            {"path": "model.safetensors", "size": w_size, "sha256": w_sha},
        ],
        conversion_revision=conversion_revision,
        conversion_details={
            "monolithic_presets": mono_names,
            "split_w8a8_presets": split_names,
            "calibration_wav": str(args.calib_wav) if args.calib_wav else None,
            "parity": parity_report,
        },
        package_names=("coremltools", "numpy", "safetensors", "torch"),
    )

    print_swift_manifest(
        "Nemotron3 runtime assets",
        artifacts,
        lambda p: p in ("learnable_sil_emb.bin", "pre_encode_proj_t.bin")
        or p.startswith("monolithic/v2/")
        or p.startswith("split/"),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
