#!/usr/bin/env python3
"""Convert pinned upstream Silero VAD v6.2.1 (PyTorch JIT) to Core ML (.mlpackage + .mlmodelc).

Architecture & 256 ms noisy-OR unrolling follow the FluidInference/mobius Silero VAD Core ML
pipeline so BuilderHelm's compiled bundle is a drop-in match for SpeechDetector.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import subprocess
import urllib.request
from pathlib import Path

import coremltools as ct
import numpy as np
import soundfile as sf
import torch
import torch.nn as nn
import torch.nn.functional as F

UPSTREAM_REPO = "snakers4/silero-vad"
UPSTREAM_TAG = "v6.2.1"
UPSTREAM_REVISION = "7e30209a3e901f9842f81b225f3e93d8199902b1"
UPSTREAM_PATH = "src/silero_vad/data/silero_vad.jit"
UPSTREAM_SHA256 = "e1122837f4154c511485fe0b9c64455f7b929c96fbb8d79fbdb336383ebd3720"
MODEL_BASENAME = "silero-vad-unified-256ms-v6.2.1"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_upstream_jit(cache_dir: Path, local_jit: Path | None) -> Path:
    if local_jit is not None:
        digest = sha256_file(local_jit)
        if digest != UPSTREAM_SHA256:
            raise ValueError(
                f"Local silero_vad.jit SHA-256 mismatch: got {digest}, expected {UPSTREAM_SHA256}"
            )
        return local_jit

    dest = cache_dir / f"silero_vad-{UPSTREAM_TAG}.jit"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        url = f"https://raw.githubusercontent.com/{UPSTREAM_REPO}/{UPSTREAM_REVISION}/{UPSTREAM_PATH}"
        print(f"Downloading {url} ...")
        urllib.request.urlretrieve(url, dest)
    digest = sha256_file(dest)
    if digest != UPSTREAM_SHA256:
        dest.unlink(missing_ok=True)
        raise ValueError(
            f"Downloaded silero_vad.jit SHA-256 mismatch: got {digest}, expected {UPSTREAM_SHA256}"
        )
    return dest


class STFTModule(nn.Module):
    def __init__(self, forward_basis: torch.Tensor, hop_length: int = 128, pad: int = 64):
        super().__init__()
        self.register_buffer("forward_basis", forward_basis.clone())
        self.hop_length = hop_length
        self.pad = pad

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.pad(x, (0, self.pad), mode="reflect")
        x = x.unsqueeze(1)
        stft_out = torch.conv1d(x, self.forward_basis, stride=self.hop_length, padding=0)
        real_part = stft_out[:, :129, :]
        imag_part = stft_out[:, 129:, :]
        return torch.sqrt(real_part * real_part + imag_part * imag_part + 1e-12)


class EncoderModule(nn.Module):
    def __init__(self, state_dict: dict[str, torch.Tensor], layer_configs: list[dict[str, int]]):
        super().__init__()
        self.layers = nn.ModuleList()
        for i in range(4):
            w = state_dict[f"_model.encoder.{i}.reparam_conv.weight"]
            b = state_dict[f"_model.encoder.{i}.reparam_conv.bias"]
            out_ch, in_ch, kernel = w.shape
            conv = nn.Conv1d(
                in_ch,
                out_ch,
                kernel,
                stride=layer_configs[i]["stride"],
                padding=layer_configs[i]["padding"],
            )
            conv.weight.data = w.clone()
            conv.bias.data = b.clone()
            self.layers.append(conv)
            self.layers.append(nn.ReLU())

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers:
            x = layer(x)
            if isinstance(layer, nn.ReLU):
                x = torch.clamp(x, max=10000.0)
        return x


class DecoderModule(nn.Module):
    def __init__(self, state_dict: dict[str, torch.Tensor]):
        super().__init__()
        self.lstm = nn.LSTM(input_size=128, hidden_size=128, batch_first=True)
        self.lstm.weight_ih_l0.data = state_dict["_model.decoder.rnn.weight_ih"].clone()
        self.lstm.weight_hh_l0.data = state_dict["_model.decoder.rnn.weight_hh"].clone()
        self.lstm.bias_ih_l0.data = state_dict["_model.decoder.rnn.bias_ih"].clone()
        self.lstm.bias_hh_l0.data = state_dict["_model.decoder.rnn.bias_hh"].clone()

        self.dropout = nn.Dropout(p=0.0)
        self.activation = nn.ReLU()
        self.final_conv = nn.Conv1d(128, 1, 1)
        self.final_conv.weight.data = state_dict["_model.decoder.decoder.2.weight"].clone()
        self.final_conv.bias.data = state_dict["_model.decoder.decoder.2.bias"].clone()
        self.sigmoid = nn.Sigmoid()

    def forward(
        self, x: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = x.transpose(1, 2)
        h0 = hidden_state.unsqueeze(0)
        c0 = cell_state.unsqueeze(0)
        lstm_out, (hn, cn) = self.lstm(x, (h0, c0))
        lstm_out = lstm_out.transpose(1, 2)
        out = self.sigmoid(self.final_conv(self.activation(self.dropout(lstm_out))))
        return out, hn.squeeze(0), cn.squeeze(0)


class UnifiedSilero256ms(nn.Module):
    """Unified 256 ms Silero VAD (64 context + 4096 samples -> 8x512 unrolled + noisy-OR)."""

    def __init__(
        self,
        state_dict: dict[str, torch.Tensor],
        stft_hop_length: int,
        stft_pad: int,
        encoder_configs: list[dict[str, int]],
    ):
        super().__init__()
        self.stft = STFTModule(
            state_dict["_model.stft.forward_basis_buffer"],
            hop_length=stft_hop_length,
            pad=stft_pad,
        )
        self.encoder = EncoderModule(state_dict, layer_configs=encoder_configs)
        self.decoder = DecoderModule(state_dict)

    def forward(
        self, audio_input: torch.Tensor, hidden_state: torch.Tensor, cell_state: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        context = audio_input[:, :64]
        current_audio = audio_input[:, 64:]

        chunks = []
        for i in range(8):
            start = i * 512
            chunk = current_audio[:, start : start + 512]
            chunks.append(torch.cat([context, chunk], dim=1))
            context = chunk[:, -64:]

        outputs = []
        h, c = hidden_state, cell_state
        for chunk_with_context in chunks:
            stft_out = self.stft(chunk_with_context)
            enc_out = self.encoder(stft_out)
            vad_out, h, c = self.decoder(enc_out, h, c)
            outputs.append(vad_out)

        stacked = torch.cat(outputs, dim=2)  # [1, 1, 8]
        one_minus = 1.0 - stacked
        product = one_minus[:, :, 0:1]
        for i in range(1, 8):
            product = product * one_minus[:, :, i : i + 1]
        final_output = 1.0 - product
        return final_output, h, c


def find_coremlcompiler() -> list[str]:
    env = os.environ.copy()
    if Path("/Applications/Xcode.app/Contents/Developer").exists() and "DEVELOPER_DIR" not in env:
        env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
    res = subprocess.run(
        ["xcrun", "--find", "coremlcompiler"],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    return [res.stdout.strip()]


def verify_python_parity(
    torch_model: UnifiedSilero256ms,
    coreml_model: ct.models.MLModel,
    speech_wav: Path | None,
) -> dict[str, float]:
    test_streams: list[tuple[str, np.ndarray]] = [
        ("silence", np.zeros(16_000, dtype=np.float32)),
        ("random", np.random.default_rng(42).standard_normal(16_000).astype(np.float32) * 0.1),
    ]
    if speech_wav is not None and speech_wav.exists():
        audio, sr = sf.read(str(speech_wav), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        assert sr == 16_000, f"Expected 16 kHz audio, got {sr}"
        test_streams.append(("speech_fixture", audio))

    max_prob_diff = 0.0
    max_state_diff = 0.0
    decision_mismatches = 0
    chunks_checked = 0
    per_stream: dict[str, dict[str, float]] = {}

    with torch.no_grad():
        for name, samples in test_streams:
            h_t = torch.zeros(1, 128, dtype=torch.float32)
            c_t = torch.zeros(1, 128, dtype=torch.float32)
            h_c = np.zeros((1, 128), dtype=np.float32)
            c_c = np.zeros((1, 128), dtype=np.float32)
            context = np.zeros(64, dtype=np.float32)
            stream_max_diff = 0.0
            stream_mismatches = 0

            for offset in range(0, len(samples), 4096):
                chunk = samples[offset : offset + 4096]
                if len(chunk) < 4096:
                    chunk = np.pad(chunk, (0, 4096 - len(chunk)))
                inp = np.concatenate([context, chunk])[None, :].astype(np.float32)
                context = chunk[-64:].copy()

                out_t, h_t, c_t = torch_model(torch.from_numpy(inp), h_t, c_t)
                pred = coreml_model.predict(
                    {"audio_input": inp, "hidden_state": h_c, "cell_state": c_c}
                )
                p_t = float(out_t.reshape(-1)[0].item())
                p_c = float(np.asarray(pred["vad_output"]).reshape(-1)[0])
                h_c = np.asarray(pred["new_hidden_state"], dtype=np.float32)
                c_c = np.asarray(pred["new_cell_state"], dtype=np.float32)

                diff = abs(p_t - p_c)
                stream_max_diff = max(stream_max_diff, diff)
                max_prob_diff = max(max_prob_diff, diff)
                if (p_t >= 0.5) != (p_c >= 0.5):
                    stream_mismatches += 1
                    decision_mismatches += 1
                max_state_diff = max(
                    max_state_diff,
                    float(np.max(np.abs(h_t.numpy() - h_c))),
                    float(np.max(np.abs(c_t.numpy() - c_c))),
                )
                chunks_checked += 1

            per_stream[name] = {
                "max_prob_diff": stream_max_diff,
                "decision_mismatches": stream_mismatches,
            }

    print(
        f"Python parity ({chunks_checked} chunks, FP16 Core ML vs FP32 PyTorch): "
        f"max_prob_diff={max_prob_diff:.6e}, decision_mismatches={decision_mismatches}, "
        f"per_stream={per_stream}"
    )
    if decision_mismatches > 0 or max_prob_diff > 0.06:
        raise RuntimeError(
            f"Parity check failed: max_prob_diff={max_prob_diff}, decision_mismatches={decision_mismatches}"
        )
    return {
        "chunks_checked": chunks_checked,
        "max_prob_diff": max_prob_diff,
        "max_state_diff": max_state_diff,
        "decision_mismatches": decision_mismatches,
        "per_stream": per_stream,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True, help="Release output directory")
    parser.add_argument("--local-jit", type=Path, default=None, help="Optional pre-downloaded silero_vad.jit")
    parser.add_argument("--speech-wav", type=Path, default=None, help="Optional 16 kHz speech WAV for parity check")
    args = parser.parse_args()

    out_dir = args.output_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    jit_path = ensure_upstream_jit(out_dir / "_cache", args.local_jit)

    print(f"Loading Silero VAD {UPSTREAM_TAG} JIT from {jit_path} ...")
    jit_model = torch.jit.load(str(jit_path), map_location="cpu")
    jit_model.eval()
    state_dict = {k: v for k, v in jit_model.state_dict().items() if "_8k" not in k}

    stft_mod = jit_model._model.stft
    hop_length = int(stft_mod.hop_length)
    pad_tuple = tuple(stft_mod.padding.padding) if hasattr(stft_mod, "padding") else (0, 0)
    stft_pad = int(pad_tuple[1] if len(pad_tuple) > 1 else pad_tuple[0])
    encoder_configs = [
        {"stride": int(block.reparam_conv.stride[0]), "padding": int(block.reparam_conv.padding[0])}
        for _, block in jit_model._model.encoder.named_children()
    ]
    print(f"Extracted config: hop={hop_length}, pad={stft_pad}, encoder={encoder_configs}")

    unified = UnifiedSilero256ms(state_dict, hop_length, stft_pad, encoder_configs)
    unified.eval()

    example_audio = torch.randn(1, 4160, dtype=torch.float32)
    example_h = torch.zeros(1, 128, dtype=torch.float32)
    example_c = torch.zeros(1, 128, dtype=torch.float32)
    with torch.no_grad():
        traced = torch.jit.trace(unified, (example_audio, example_h, example_c))

    print("Converting traced graph to Core ML MLProgram ...")
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="audio_input", shape=(1, 4160), dtype=np.float32),
            ct.TensorType(name="hidden_state", shape=(1, 128), dtype=np.float32),
            ct.TensorType(name="cell_state", shape=(1, 128), dtype=np.float32),
        ],
        outputs=[
            ct.TensorType(name="vad_output"),
            ct.TensorType(name="new_hidden_state"),
            ct.TensorType(name="new_cell_state"),
        ],
        minimum_deployment_target=ct.target.iOS15,
        convert_to="mlprogram",
    )
    mlmodel.author = "BuilderHelm (converted from Silero Team silero-vad v6.2.1)"
    mlmodel.license = "MIT"
    mlmodel.version = "6.2.1"
    mlmodel.short_description = (
        "Silero VAD v6.2.1 unified 256 ms model (64 context + 4096 samples, 8x512 unrolled with noisy-OR)"
    )

    mlpackage_path = out_dir / f"{MODEL_BASENAME}.mlpackage"
    if mlpackage_path.exists():
        shutil.rmtree(mlpackage_path)
    mlmodel.save(str(mlpackage_path))
    print(f"Saved {mlpackage_path}")

    parity = verify_python_parity(unified, mlmodel, args.speech_wav)

    mlmodelc_path = out_dir / f"{MODEL_BASENAME}.mlmodelc"
    if mlmodelc_path.exists():
        shutil.rmtree(mlmodelc_path)
    compiler = find_coremlcompiler()
    print(f"Compiling with {compiler[0]} ...")
    subprocess.run(
        compiler + ["compile", str(mlpackage_path), str(out_dir)],
        check=True,
    )
    if not mlmodelc_path.exists():
        raise RuntimeError(f"Expected compiled bundle at {mlmodelc_path}")

    # Clean internal cache before hashing release artifacts.
    shutil.rmtree(out_dir / "_cache", ignore_errors=True)

    manifest_files = []
    for file_path in sorted(mlmodelc_path.rglob("*")):
        if file_path.is_file():
            rel = file_path.relative_to(out_dir).as_posix()
            manifest_files.append(
                {
                    "path": rel,
                    "size": file_path.stat().st_size,
                    "sha256": sha256_file(file_path),
                }
            )

    provenance = {
        "model_id": "silero-vad-v6.2.1",
        "upstream_repository": UPSTREAM_REPO,
        "upstream_tag": UPSTREAM_TAG,
        "upstream_revision": UPSTREAM_REVISION,
        "upstream_file": UPSTREAM_PATH,
        "upstream_sha256": UPSTREAM_SHA256,
        "license": "MIT",
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "coremltools": ct.__version__,
            "numpy": np.__version__,
            "macos": platform.mac_ver()[0],
            "arch": platform.machine(),
        },
        "parity": parity,
        "compiled_files": manifest_files,
    }
    provenance_path = out_dir / "provenance.json"
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n")
    print(f"\nWrote {provenance_path}")

    print("\nSwift ModelDownload file entries:")
    for entry in manifest_files:
        print(
            f'.init(path: "{entry["path"]}", size: {entry["size"]}, sha256: "{entry["sha256"]}"),'
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
