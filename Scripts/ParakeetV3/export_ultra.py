#!/usr/bin/env python3
"""Export pinned Moondream Ultra weights for the BuilderHelmAudio TDT runtime."""

import argparse
import gc
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import coremltools as ct
import numpy as np
from safetensors import safe_open
import torch

from model import Encoder, EncoderExport, Joint, Predictor


ULTRA_REVISION = "73175eb7aeb0d82f1e2a6b53b3aabc10a90bcd0b"
ULTRA_FILES = {
    "config.json": "e747b85e1bdfd300c8b8ac63bac8dd5221f8fe9bc275b48d06c735fcd6971b6e",
    "model.safetensors": "c9608f36d0ab956c14bfcc525479b0746b3b42a56f6949ec85c14eb7466717dc",
    "tokenizer.json": "bd321b096832a3f270bd3b2a88823957920f1a5c5ada71114a26ea729d0cbe91",
}
FRONTEND_REVISION = "3578e62cd8d94e56337bcc23e8b21e7f25617fbf"
FRONTEND_CONFIG_SHA = "c8bfaab9c017738885809f320f564219ee297f8ea32a2456b1d3abe7cba5ef7e"
WINDOWS = {"w15": 240_000, "w30": 480_000}
ENCODER_STAGES = ("Encoder", "EncoderTail")
ENCODER_NAMES = {
    "conv.batch_norm": "conv.norm",
    "self_attn.linear_q": "self_attn.q_proj",
    "self_attn.linear_k": "self_attn.k_proj",
    "self_attn.linear_v": "self_attn.v_proj",
    "self_attn.linear_out": "self_attn.o_proj",
    "self_attn.linear_pos": "self_attn.relative_k_proj",
    "self_attn.pos_bias_u": "self_attn.bias_u",
    "self_attn.pos_bias_v": "self_attn.bias_v",
}
JOINT_NAMES = {"enc": "encoder_projector", "pred": "decoder.decoder_projector", "out": "joint.head"}


def sha256(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(directory, files):
    for name, digest in files.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Unexpected SHA-256 for {directory / name}")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def encoder_source_name(name):
    if name.startswith("pre_encode.conv."):
        return name.replace("pre_encode.conv.", "encoder.subsampling.layers.", 1)
    if name.startswith("pre_encode.out."):
        return name.replace("pre_encode.out.", "encoder.subsampling.linear.", 1)
    layer, param = name.split(".", 2)[1:]
    for target, source in ENCODER_NAMES.items():
        if param == target or param.startswith(target + "."):
            param = source + param[len(target):]
            break
    return f"encoder.layers.{layer}.{param}"


def decoder_source_name(name):
    return "decoder.embedding.weight" if name == "embed.weight" else f"decoder.{name}"


def joint_source_name(name):
    part, parameter = name.split(".")
    return f"{JOINT_NAMES[part]}.{parameter}"


def load_ultra(path):
    with torch.device("meta"):
        encoder, predictor, joint = Encoder(), Predictor(), Joint()

    with safe_open(path, framework="pt", device="cpu") as checkpoint:
        used = set()
        for module, source_name in (
            (encoder, encoder_source_name),
            (predictor, decoder_source_name),
            (joint, joint_source_name),
        ):
            weights = {}
            for name, expected in module.state_dict().items():
                source = source_name(name)
                if source in used:
                    raise ValueError(f"Tensor mapped twice: {source}")
                tensor = checkpoint.get_tensor(source)
                if tensor.shape != expected.shape:
                    raise ValueError(f"Bad tensor shape for {source}: {tensor.shape}")
                weights[name] = tensor.to(dtype=expected.dtype)
                used.add(source)
            module.load_state_dict(weights, strict=True, assign=True)
            module.eval()

        # The V3 runtime uses its own silence-aligned windows. The upstream
        # auxiliary VAD head is independent of the TDT logits.
        unused = sorted(set(checkpoint.keys()) - used)
        if any(not key.startswith("vad_head.") for key in unused):
            raise ValueError(f"Unmapped Ultra tensors: {unused}")
    return EncoderExport(encoder).eval(), predictor, joint, unused


def export_component(module, example, inputs, outputs, destination):
    with torch.no_grad():
        traced = torch.jit.trace(module, example, strict=True, check_trace=False)
    model = ct.convert(
        traced, convert_to="mlprogram", minimum_deployment_target=ct.target.iOS18,
        compute_precision=ct.precision.FLOAT16, compute_units=ct.ComputeUnit.CPU_ONLY,
        skip_model_load=True,
        inputs=[ct.TensorType(name=name, shape=tensor.shape,
                              dtype=np.int32 if tensor.dtype == torch.int32 else np.float32)
                for name, tensor in zip(inputs, example, strict=True)],
        outputs=[ct.TensorType(name=name, dtype=np.int32 if name == "encoder_length" else np.float32)
                 for name in outputs],
    )
    model.author = "Moondream and NVIDIA; Core ML conversion by BuilderHelm"
    model.license = "CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)"
    model.save(str(destination))


def quantize_encoder(source, destination):
    model = ct.models.MLModel(str(source), skip_model_load=True)
    options = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2048,
        )
    )
    quantized = ct.optimize.coreml.linear_quantize_weights(model, config=options)
    if not any(op.type == "constexpr_affine_dequantize" or op.type == "constexpr_blockwise_shift_scale"
               for function in quantized.get_spec().mlProgram.functions.values()
               for block in function.block_specializations.values()
               for op in block.operations):
        raise ValueError(f"Encoder compression produced no dequantization operations in {source}")
    quantized.save(str(destination))


def package_variant(work, variant, release, template_config, unused):
    directory = work / variant
    bundle = directory / "bundle"
    bundle.mkdir(parents=True)
    for name in ("Preprocessor.mlpackage", "Predictor.mlpackage", "Joint.mlpackage"):
        shutil.copytree(work / name, bundle / name)
    shutil.copy2(work / "vocab.json", bundle)

    for index, name in enumerate(ENCODER_STAGES, 1):
        functions = ct.utils.MultiFunctionDescriptor()
        for window in WINDOWS:
            split = work / window / f"{window}_chunk{index}.mlpackage"
            if variant == "int8":
                compressed = directory / f"{window}-{name}.mlpackage"
                quantize_encoder(split, compressed)
                split = compressed
            functions.add_function(str(split), "main", window)
        functions.default_function_name = "w15"
        ct.utils.save_multifunction(functions, str(bundle / f"{name}.mlpackage"))

    config = dict(template_config)
    config.pop("export_metadata", None)
    config.update(source_revision=ULTRA_REVISION, license="Moondream and NVIDIA CC BY 4.0",
                  precision="fp16", encoder_weight_format=variant)
    config["files"] = {str(path.relative_to(bundle)): sha256(path)
                       for path in sorted(bundle.rglob("*")) if path.is_file()}
    write_json(bundle / "config.json", config)
    write_json(bundle / "export-record.json", {
        "source": "moondream/parakeet-ultra",
        "source_revision": ULTRA_REVISION,
        "source_files": ULTRA_FILES,
        "frontend": "BuilderHelm/Parakeet-TDT-0.6B-V3-CoreML",
        "frontend_revision": FRONTEND_REVISION,
        "frontend_config_sha256": FRONTEND_CONFIG_SHA,
        "encoder_weight_format": variant,
        "compute_precision": "fp16",
        "unused_auxiliary_weights": unused,
        "torch": torch.__version__,
        "coremltools": ct.__version__,
        "config_sha256": sha256(bundle / "config.json"),
    })
    bundle.rename(release)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Pinned Moondream snapshot")
    parser.add_argument("--v3-bundle", required=True, type=Path, help="Pinned V3 frontend and vocabulary")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("--out must be a new directory")
    verify(args.source, ULTRA_FILES)
    verify(args.v3_bundle, {"config.json": FRONTEND_CONFIG_SHA})
    config = json.loads((args.v3_bundle / "config.json").read_text())
    verify(args.v3_bundle, {name: digest for name, digest in config["files"].items()
                           if name.startswith("Preprocessor.mlpackage/") or name == "vocab.json"})
    tokenizer = json.loads((args.source / "tokenizer.json").read_text())["model"]["vocab"]
    vocabulary = sorted(tokenizer, key=tokenizer.get)
    if vocabulary != json.loads((args.v3_bundle / "vocab.json").read_text()):
        raise ValueError("Ultra tokenizer differs from the V3 frontend bundle vocabulary")

    torch.set_num_threads(4)
    encoder, predictor, joint, unused = load_ultra(args.source / "model.safetensors")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ultra-export-", dir=args.out.parent) as temporary:
        work = Path(temporary)
        shutil.copytree(args.v3_bundle / "Preprocessor.mlpackage", work / "Preprocessor.mlpackage")
        shutil.copy2(args.v3_bundle / "vocab.json", work)

        state = torch.zeros(2, 1, 640)
        export_component(predictor, (torch.tensor([[8192]], dtype=torch.int32), state, state.clone()),
                         ("targets", "h_in", "c_in"), ("decoder", "h_out", "c_out"), work / "Predictor.mlpackage")
        export_component(joint, (torch.zeros(1, 1024, 1), torch.zeros(1, 640, 1)),
                         ("encoder_step", "decoder_step"), ("logits",), work / "Joint.mlpackage")

        for window, samples in WINDOWS.items():
            frames = samples // 160 + 1
            export_path = work / f"{window}.mlpackage"
            export_component(encoder, (torch.zeros(1, 128, frames), torch.tensor([frames - 1], dtype=torch.int32)),
                             ("mel", "mel_length"), ("encoder", "encoder_length"), export_path)
            ct.models.utils.bisect_model(str(export_path), str(work / window), check_output_correctness=False)
            shutil.rmtree(export_path)
        del encoder, predictor, joint
        gc.collect()

        release = work / "release"
        release.mkdir()
        for variant in ("fp16", "int8"):
            package_variant(work, variant, release / variant, config, unused)
        release.rename(args.out)


if __name__ == "__main__":
    main()
