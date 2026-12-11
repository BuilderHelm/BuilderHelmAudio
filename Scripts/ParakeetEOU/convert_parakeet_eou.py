#!/usr/bin/env python3
# Adapted from FluidInference/mobius (Apache-2.0) for BuilderHelmAudio.
# Upstream model: nvidia/parakeet_realtime_eou_120m-v1 (NVIDIA Open Model License).
"""Convert NVIDIA Parakeet Realtime EOU 120M (.nemo) to Core ML (160ms, 320ms, 1280ms profiles)."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import coremltools as ct
import nemo.collections.asr as nemo_asr
import numpy as np
import torch
import torch.nn as nn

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
    save_mlpackage,
    verify_sha256,
    write_provenance,
)

UPSTREAM_REPOSITORY = "nvidia/parakeet_realtime_eou_120m-v1"
UPSTREAM_REVISION_DEFAULT = "a7e2b4629593dce0ec19f600e00e9904353fda2d"
UPSTREAM_NEMO_FILENAME = "parakeet_realtime_eou_120m-v1.nemo"
UPSTREAM_NEMO_SHA256 = "6603a22a53b7c1a4bac4736cb24628fb568a7102ba931a28c799e2e72f109893"
COREML_LICENSE = "NVIDIA Open Model License"
JOINT_TOP_K = 64


@dataclass(frozen=True)
class EouProfileSpec:
    name: str
    chunk_size: int
    shift_size: int
    mel_frames: int
    pre_cache_frames: int
    slice_output_len: Optional[int]  # None -> keep full encoder output width (matches FluidInference 320ms/1280ms)
    description: str


PROFILES: dict[str, EouProfileSpec] = {
    "160ms": EouProfileSpec(
        name="160ms",
        chunk_size=3,
        shift_size=1,
        mel_frames=17,
        pre_cache_frames=16,
        slice_output_len=2,
        description="Parakeet Realtime EOU 120M streaming encoder (160ms low-latency profile)",
    ),
    "320ms": EouProfileSpec(
        name="320ms",
        chunk_size=8,
        shift_size=4,
        mel_frames=64,
        pre_cache_frames=9,
        slice_output_len=None,
        description="Parakeet Realtime EOU 120M streaming encoder (320ms accuracy-balanced profile)",
    ),
    "1280ms": EouProfileSpec(
        name="1280ms",
        chunk_size=16,
        shift_size=16,
        mel_frames=129,
        pre_cache_frames=16,
        slice_output_len=None,
        description="Parakeet Realtime EOU 120M streaming encoder (1280ms high-throughput profile)",
    ),
}


class StreamingEncoderWrapper(nn.Module):
    """Cache-aware streaming FastConformer encoder with mel pre-cache loopback."""

    def __init__(
        self,
        encoder: nn.Module,
        pre_cache_frames: int,
        slice_output_len: Optional[int],
        max_cache_len: int = 70,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.pre_cache_frames = int(pre_cache_frames)
        self.slice_output_len = int(slice_output_len) if slice_output_len is not None else None
        self.max_cache_len = int(max_cache_len)

    def forward(
        self,
        audio_signal: torch.Tensor,
        audio_length: torch.Tensor,
        pre_cache: torch.Tensor,
        cache_last_channel: torch.Tensor,
        cache_last_time: torch.Tensor,
        cache_last_channel_len: torch.Tensor,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        full_input = torch.cat([pre_cache, audio_signal], dim=2)
        full_length = audio_length + self.pre_cache_frames
        new_pre_cache = full_input[:, :, -self.pre_cache_frames :]

        (
            encoded,
            encoded_length,
            new_cache_last_channel,
            new_cache_last_time,
            new_cache_last_channel_len,
        ) = self.encoder(
            audio_signal=full_input,
            length=full_length.to(dtype=torch.long),
            cache_last_channel=cache_last_channel,
            cache_last_time=cache_last_time,
            cache_last_channel_len=cache_last_channel_len.to(dtype=torch.long),
        )

        if self.slice_output_len is not None:
            encoded_output = encoded[:, :, : self.slice_output_len]
            encoded_length = torch.clamp(encoded_length, max=self.slice_output_len).to(dtype=torch.int32)
        else:
            encoded_output = encoded
            encoded_length = encoded_length.to(dtype=torch.int32)

        new_cache_last_channel_len = torch.clamp(
            new_cache_last_channel_len, max=self.max_cache_len
        ).to(dtype=torch.int32)
        return (
            encoded_output,
            encoded_length,
            new_pre_cache,
            new_cache_last_channel,
            new_cache_last_time,
            new_cache_last_channel_len,
        )


class DecoderWrapper(nn.Module):
    """Single-step RNNT prediction network (1-layer 640-dim LSTM)."""

    def __init__(self, module: nn.Module) -> None:
        super().__init__()
        self.module = module

    def forward(
        self,
        targets: torch.Tensor,
        target_length: torch.Tensor,
        h_in: torch.Tensor,
        c_in: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        decoder_output, _, new_state = self.module(
            targets=targets.to(dtype=torch.long),
            target_length=target_length.to(dtype=torch.long),
            states=[h_in, c_in],
        )
        return decoder_output, new_state[0], new_state[1]


class JointDecisionSingleStep(nn.Module):
    """Single-step RNNT joint network + greedy argmax/prob + top-K logits."""

    def __init__(self, joint: nn.Module, vocab_size: int, top_k: int = JOINT_TOP_K) -> None:
        super().__init__()
        self.joint = joint
        self.vocab_with_blank = int(vocab_size) + 1
        self.top_k = int(top_k)

    def forward(
        self, encoder_step: torch.Tensor, decoder_step: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        enc = encoder_step.transpose(1, 2)
        dec = decoder_step.transpose(1, 2)
        enc_proj = self.joint.enc(enc)
        dec_proj = self.joint.pred(dec)
        x = enc_proj.unsqueeze(2) + dec_proj.unsqueeze(1)
        x = self.joint.joint_net[0](x)
        x = self.joint.joint_net[1](x)
        logits = self.joint.joint_net[2](x)
        token_logits = logits[..., : self.vocab_with_blank]

        token_id = torch.argmax(token_logits, dim=-1).to(dtype=torch.int32)
        probs = torch.softmax(token_logits, dim=-1)
        token_prob = torch.gather(probs, dim=-1, index=token_id.long().unsqueeze(-1)).squeeze(-1)

        top_k_logits, top_k_ids_long = torch.topk(
            token_logits, k=min(self.top_k, token_logits.shape[-1]), dim=-1
        )
        top_k_ids = top_k_ids_long.to(dtype=torch.int32)
        return token_id, token_prob, top_k_ids, top_k_logits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nemo-path", type=Path, required=True, help="Local parakeet_realtime_eou_120m-v1.nemo path")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument(
        "--profiles",
        default="160ms,320ms,1280ms",
        help="Comma-separated profiles to export (subset of: 160ms,320ms,1280ms)",
    )
    parser.add_argument("--upstream-revision", default=UPSTREAM_REVISION_DEFAULT)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    ensure_xcode_developer_dir()

    selected_profiles = [p.strip() for p in args.profiles.split(",") if p.strip()]
    for name in selected_profiles:
        if name not in PROFILES:
            raise ValueError(f"Unknown profile '{name}'. Choose from: {list(PROFILES.keys())}")

    nemo_path = args.nemo_path.resolve()
    nemo_size, nemo_sha256 = verify_sha256(nemo_path, UPSTREAM_NEMO_SHA256)
    print(f"Verified upstream checkpoint: {nemo_path.name} ({nemo_size:,} bytes, sha256={nemo_sha256[:16]}...)")

    repo_root = Path(__file__).resolve().parents[2]
    conversion_revision = git_revision(repo_root, allow_dirty=args.allow_dirty)

    work_dir = args.work_dir.resolve()
    release_dir = args.release_dir.resolve()
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if release_dir.exists():
        shutil.rmtree(release_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    release_dir.mkdir(parents=True, exist_ok=True)

    print("Restoring NeMo EncDecRNNTBPEModel...")
    asr_model = nemo_asr.models.EncDecRNNTBPEModel.restore_from(str(nemo_path), map_location="cpu")
    asr_model.eval()
    encoder = asr_model.encoder.eval()

    vocab_size = int(asr_model.tokenizer.vocab_size)
    blank_idx = int(asr_model.decoder.blank_idx)
    pred_hidden = int(asr_model.decoder.pred_hidden)
    pred_layers = int(asr_model.decoder.pred_rnn_layers)
    d_model = int(asr_model.cfg.encoder.d_model)
    n_mels = int(asr_model.cfg.preprocessor.features)

    user_meta = {
        "com.builderhelm.source_repository": UPSTREAM_REPOSITORY,
        "com.builderhelm.source_revision": args.upstream_revision,
        "com.builderhelm.source_files": json.dumps({UPSTREAM_NEMO_FILENAME: nemo_sha256}, sort_keys=True),
        "com.builderhelm.conversion_repository": CONVERSION_REPOSITORY,
        "com.builderhelm.conversion_revision": conversion_revision,
    }

    vocab = {str(i): asr_model.tokenizer.ids_to_tokens([i])[0] for i in range(vocab_size)}
    vocab_json_text = json.dumps(vocab, indent=2, ensure_ascii=False) + "\n"

    decoder_export_flag = getattr(asr_model.decoder, "_rnnt_export", False)
    asr_model.decoder._rnnt_export = True

    parity_report: dict[str, dict] = {}
    pending_enc_checks: list[tuple[EouProfileSpec, object, Path, dict[str, np.ndarray], list[np.ndarray]]] = []

    try:
        # Phase 1: Trace & convert all PyTorch models BEFORE calling Core ML .predict() (avoids CoreML/JIT GIL conflict)
        # 1a. Shared Decoder (FP16)
        print("\n[Shared 1/2] Tracing & converting decoder (FP16)...")
        dec_wrapper = DecoderWrapper(asr_model.decoder.eval()).eval()
        targets = torch.full((1, 1), fill_value=blank_idx, dtype=torch.int32)
        target_length = torch.tensor([1], dtype=torch.int32)
        h_in = torch.zeros(pred_layers, 1, pred_hidden, dtype=torch.float32)
        c_in = torch.zeros(pred_layers, 1, pred_hidden, dtype=torch.float32)

        with torch.no_grad():
            pt_dec_out = dec_wrapper(targets, target_length, h_in, c_in)
            traced_dec = torch.jit.trace(dec_wrapper, (targets, target_length, h_in, c_in), strict=False).eval()

        dec_mlmodel = ct.convert(
            traced_dec,
            convert_to="mlprogram",
            inputs=[
                ct.TensorType(name="targets", shape=(1, 1), dtype=np.int32),
                ct.TensorType(name="target_length", shape=(1,), dtype=np.int32),
                ct.TensorType(name="h_in", shape=tuple(h_in.shape), dtype=np.float32),
                ct.TensorType(name="c_in", shape=tuple(c_in.shape), dtype=np.float32),
            ],
            outputs=[
                ct.TensorType(name="decoder", dtype=np.float32),
                ct.TensorType(name="h_out", dtype=np.float32),
                ct.TensorType(name="c_out", dtype=np.float32),
            ],
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.iOS17,
            compute_precision=ct.precision.FLOAT16,
        )
        shared_mlpkg_dir = work_dir / "shared_mlpackages"
        dec_pkg = save_mlpackage(
            dec_mlmodel,
            shared_mlpkg_dir / "decoder.mlpackage",
            license_name=COREML_LICENSE,
            version="parakeet-realtime-eou-120m-v1",
            description="Parakeet Realtime EOU 120M RNNT decoder",
            metadata=user_meta,
        )

        # 1b. Shared Single-step Joint Decision (FP16)
        print("\n[Shared 2/2] Tracing & converting joint_decision (FP16)...")
        joint_wrapper = JointDecisionSingleStep(asr_model.joint.eval(), vocab_size=vocab_size, top_k=JOINT_TOP_K).eval()
        torch.manual_seed(42)
        enc_step = torch.randn(1, d_model, 1, dtype=torch.float32)
        dec_step = pt_dec_out[0][:, :, :1].contiguous()
        with torch.no_grad():
            pt_joint_out = joint_wrapper(enc_step, dec_step)
            traced_joint = torch.jit.trace(joint_wrapper, (enc_step, dec_step), strict=False).eval()

        joint_mlmodel = ct.convert(
            traced_joint,
            convert_to="mlprogram",
            inputs=[
                ct.TensorType(name="encoder_step", shape=(1, d_model, 1), dtype=np.float32),
                ct.TensorType(name="decoder_step", shape=(1, pred_hidden, 1), dtype=np.float32),
            ],
            outputs=[
                ct.TensorType(name="token_id", dtype=np.int32),
                ct.TensorType(name="token_prob", dtype=np.float32),
                ct.TensorType(name="top_k_ids", dtype=np.int32),
                ct.TensorType(name="top_k_logits", dtype=np.float32),
            ],
            compute_units=ct.ComputeUnit.ALL,
            minimum_deployment_target=ct.target.iOS17,
            compute_precision=ct.precision.FLOAT16,
        )
        joint_pkg = save_mlpackage(
            joint_mlmodel,
            shared_mlpkg_dir / "joint_decision.mlpackage",
            license_name=COREML_LICENSE,
            version="parakeet-realtime-eou-120m-v1",
            description="Parakeet Realtime EOU 120M single-step joint decision",
            metadata=user_meta,
        )

        # 1c. Profile-specific Streaming Encoders (160ms, 320ms, 1280ms)
        for profile_name in selected_profiles:
            spec = PROFILES[profile_name]
            print(f"\n=== Tracing & converting profile {spec.name} (chunk={spec.chunk_size}, shift={spec.shift_size}, mel={spec.mel_frames}, pre_cache={spec.pre_cache_frames}) ===")
            encoder.setup_streaming_params(chunk_size=spec.chunk_size, shift_size=spec.shift_size)
            cache_last_channel, cache_last_time, cache_last_channel_len = encoder.get_initial_cache_state(
                batch_size=1, device="cpu"
            )
            cache_last_channel_len = cache_last_channel_len.to(dtype=torch.int32)
            max_cache_len = int(cache_last_channel.shape[2])

            torch.manual_seed(42)
            mel_chunk = torch.randn(1, n_mels, spec.mel_frames, dtype=torch.float32)
            mel_len = torch.tensor([spec.mel_frames], dtype=torch.int32)
            pre_cache = torch.zeros(1, n_mels, spec.pre_cache_frames, dtype=torch.float32)

            enc_wrapper = StreamingEncoderWrapper(
                encoder=encoder,
                pre_cache_frames=spec.pre_cache_frames,
                slice_output_len=spec.slice_output_len,
                max_cache_len=max_cache_len,
            ).eval()

            with torch.no_grad():
                pt_enc_out = enc_wrapper(
                    mel_chunk, mel_len, pre_cache, cache_last_channel, cache_last_time, cache_last_channel_len
                )
                print(f"  [{spec.name}] PyTorch output shapes:", [tuple(t.shape) for t in pt_enc_out])
                traced_enc = torch.jit.trace(
                    enc_wrapper,
                    (mel_chunk, mel_len, pre_cache, cache_last_channel, cache_last_time, cache_last_channel_len),
                    strict=False,
                ).eval()

            enc_mlmodel = ct.convert(
                traced_enc,
                convert_to="mlprogram",
                inputs=[
                    ct.TensorType(name="audio_signal", shape=tuple(mel_chunk.shape), dtype=np.float32),
                    ct.TensorType(name="audio_length", shape=(1,), dtype=np.int32),
                    ct.TensorType(name="pre_cache", shape=tuple(pre_cache.shape), dtype=np.float32),
                    ct.TensorType(name="cache_last_channel", shape=tuple(cache_last_channel.shape), dtype=np.float32),
                    ct.TensorType(name="cache_last_time", shape=tuple(cache_last_time.shape), dtype=np.float32),
                    ct.TensorType(name="cache_last_channel_len", shape=(1,), dtype=np.int32),
                ],
                outputs=[
                    ct.TensorType(name="encoded_output", dtype=np.float32),
                    ct.TensorType(name="encoded_length", dtype=np.int32),
                    ct.TensorType(name="new_pre_cache", dtype=np.float32),
                    ct.TensorType(name="new_cache_last_channel", dtype=np.float32),
                    ct.TensorType(name="new_cache_last_time", dtype=np.float32),
                    ct.TensorType(name="new_cache_last_channel_len", dtype=np.int32),
                ],
                compute_units=ct.ComputeUnit.ALL,
                minimum_deployment_target=ct.target.iOS17,
                compute_precision=ct.precision.FLOAT16,
            )

            mlpkg_dir = release_dir / "mlpackages" / spec.name
            mlpkg_dir.mkdir(parents=True, exist_ok=True)
            enc_pkg = save_mlpackage(
                enc_mlmodel,
                mlpkg_dir / "streaming_encoder.mlpackage",
                license_name=COREML_LICENSE,
                version=f"parakeet-realtime-eou-120m-v1-{spec.name}",
                description=spec.description,
                metadata=user_meta,
            )
            pending_enc_checks.append(
                (
                    spec,
                    enc_mlmodel,
                    enc_pkg,
                    {
                        "audio_signal": mel_chunk.numpy(),
                        "audio_length": mel_len.numpy(),
                        "pre_cache": pre_cache.numpy(),
                        "cache_last_channel": cache_last_channel.numpy(),
                        "cache_last_time": cache_last_time.numpy(),
                        "cache_last_channel_len": cache_last_channel_len.numpy(),
                    },
                    [t.numpy() for t in pt_enc_out],
                )
            )

        # Phase 2: Numerical parity verification (isolated subprocess per model to avoid macOS CoreML/pybind11 GIL issues)
        print("\n=== Verifying PyTorch vs Core ML parity ===")
        dec_cm = predict_mlpackage_isolated(
            dec_pkg,
            {
                "targets": targets.numpy(),
                "target_length": target_length.numpy(),
                "h_in": h_in.numpy(),
                "c_in": c_in.numpy(),
            },
        )
        dec_diff = float(np.max(np.abs(dec_cm["decoder"] - pt_dec_out[0].numpy())))
        print(f"  decoder max abs diff: {dec_diff:.6f}")

        joint_cm = predict_mlpackage_isolated(
            joint_pkg, {"encoder_step": enc_step.numpy(), "decoder_step": dec_step.numpy()}
        )
        joint_diff = float(np.max(np.abs(joint_cm["top_k_logits"] - pt_joint_out[3].numpy())))
        token_match = int(joint_cm["token_id"].item()) == int(pt_joint_out[0].item())
        print(f"  joint_decision top_k max diff: {joint_diff:.6f} (token_id match={token_match})")
        assert token_match, "Joint argmax token_id mismatch between PyTorch and Core ML!"

        parity_report["shared"] = {
            "decoder_max_abs_diff": dec_diff,
            "joint_top_k_max_abs_diff": joint_diff,
            "joint_token_id_match": token_match,
        }

        for spec, _enc_mlmodel, enc_pkg, enc_inputs, pt_np_out in pending_enc_checks:
            enc_cm = predict_mlpackage_isolated(enc_pkg, enc_inputs)
            enc_diff = float(np.max(np.abs(enc_cm["encoded_output"] - pt_np_out[0])))
            len_match = enc_cm["encoded_length"].tolist() == pt_np_out[1].tolist()
            ch_len_match = enc_cm["new_cache_last_channel_len"].tolist() == pt_np_out[5].tolist()
            print(
                f"  [{spec.name}] Core ML parity: max_diff={enc_diff:.6f}, "
                f"out_shape={enc_cm['encoded_output'].shape}, enc_len={enc_cm['encoded_length'].tolist()}, "
                f"new_cache_len={enc_cm['new_cache_last_channel_len'].tolist()}"
            )
            assert len_match and ch_len_match, f"Length mismatch for {spec.name}"
            assert enc_diff < 0.05, f"Excessive parity diff {enc_diff} for {spec.name}"

            parity_report[spec.name] = {
                "streaming_encoder_max_abs_diff": enc_diff,
                "encoded_output_shape": list(enc_cm["encoded_output"].shape),
                "encoded_length": enc_cm["encoded_length"].tolist(),
                "new_cache_last_channel_len": enc_cm["new_cache_last_channel_len"].tolist(),
            }

        # Phase 3: Compile all .mlpackage bundles via coremlcompiler
        print("\n=== Compiling .mlpackage -> .mlmodelc ===")
        shared_compiled_dir = work_dir / "shared_compiled"
        dec_compiled = compile_mlpackage(dec_pkg, shared_compiled_dir)
        joint_compiled = compile_mlpackage(joint_pkg, shared_compiled_dir)

        for spec, _enc_mlmodel, enc_pkg, _enc_inputs, _pt_np_out in pending_enc_checks:
            profile_dir = release_dir / spec.name
            profile_dir.mkdir(parents=True, exist_ok=True)
            compile_mlpackage(enc_pkg, profile_dir)
            shutil.copytree(dec_compiled, profile_dir / "decoder.mlmodelc")
            shutil.copytree(joint_compiled, profile_dir / "joint_decision.mlmodelc")
            (profile_dir / "vocab.json").write_text(vocab_json_text, encoding="utf-8")

        shutil.copytree(dec_pkg, release_dir / "mlpackages" / "shared" / "decoder.mlpackage")
        shutil.copytree(joint_pkg, release_dir / "mlpackages" / "shared" / "joint_decision.mlpackage")

    finally:
        asr_model.decoder._rnnt_export = decoder_export_flag

    # Write NOTICE.md and README.md
    (release_dir / "NOTICE.md").write_text(
        "# Attribution & License Notice\n\n"
        "This Core ML model bundle is derived from:\n\n"
        f"- **Upstream model:** `{UPSTREAM_REPOSITORY}` (revision `{args.upstream_revision}`)\n"
        "- **Upstream license:** NVIDIA Open Model License "
        "(https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/)\n"
        "- **Upstream authors:** NVIDIA Corporation\n"
        "- **Conversion pipeline:** BuilderHelmAudio `Scripts/ParakeetEOU` "
        "(adapted from FluidInference/mobius under Apache-2.0)\n",
        encoding="utf-8",
    )
    (release_dir / "README.md").write_text(
        "---\n"
        "license: other\n"
        "license_name: nvidia-open-model-license\n"
        "license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/\n"
        "language:\n"
        "  - en\n"
        "tags:\n"
        "  - coreml\n"
        "  - automatic-speech-recognition\n"
        "  - streaming\n"
        "  - parakeet\n"
        "  - builderhelm\n"
        "---\n\n"
        "# BuilderHelm Parakeet Realtime EOU 120M (Core ML)\n\n"
        f"Core ML conversion of [`{UPSTREAM_REPOSITORY}`](https://huggingface.co/{UPSTREAM_REPOSITORY}) "
        f"pinned to revision `{args.upstream_revision}` for BuilderHelmAudio (`160ms`, `320ms`, and `1280ms` streaming profiles).\n\n"
        "## Included Profiles\n\n"
        "- `160ms/` — ultra-low latency (`17` mel frames, `16` pre-cache, `2` valid output frames)\n"
        "- `320ms/` — accuracy-balanced (`64` mel frames, `9` pre-cache, `4` valid output frames)\n"
        "- `1280ms/` — high-throughput streaming (`129` mel frames, `16` pre-cache, `16` valid output frames)\n"
        "- Each profile contains `streaming_encoder.mlmodelc`, `decoder.mlmodelc`, `joint_decision.mlmodelc`, and `vocab.json`.\n"
        "- `mlpackages/` — uncompiled `.mlpackage` sources\n"
        "- `provenance.json` — full SHA-256 input & output manifest\n",
        encoding="utf-8",
    )

    _, artifacts = write_provenance(
        release_dir,
        license_name=COREML_LICENSE,
        source_repository=UPSTREAM_REPOSITORY,
        source_revision=args.upstream_revision,
        source_files=[{"path": UPSTREAM_NEMO_FILENAME, "size": nemo_size, "sha256": nemo_sha256}],
        conversion_revision=conversion_revision,
        conversion_details={"profiles": selected_profiles, "parity": parity_report},
        package_names=("coremltools", "nemo_toolkit", "numpy", "torch", "torchaudio", "soundfile"),
    )

    for profile_name in selected_profiles:
        print_swift_manifest(
            f"ParakeetEOU {profile_name}",
            artifacts,
            lambda p, pref=f"{profile_name}/": p.startswith(pref),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
