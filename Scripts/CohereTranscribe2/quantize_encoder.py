"""Apply symmetric per-channel INT8 weight-only compression to the FP16 encoder."""

import argparse
from collections import Counter
from pathlib import Path

import coremltools as ct
from coremltools.optimize import coreml


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fp16_encoder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".mlpackage":
        parser.error("Output must be a new .mlpackage path.")

    encoder = ct.models.MLModel(str(args.fp16_encoder), skip_model_load=True)
    if encoder.user_defined_metadata.get("stage") != "FP16 projected encoder":
        raise ValueError("The source package must be the FP16 encoder.")
    config = coreml.OptimizationConfig(global_config=coreml.OpLinearQuantizerConfig(
        mode="linear_symmetric", dtype="int8", granularity="per_channel", weight_threshold=2048,
    ))
    package = coreml.linear_quantize_weights(encoder, config=config)
    package.user_defined_metadata["stage"] = "INT8 weights, FP16 projected encoder"
    package.user_defined_metadata["quantization"] = "symmetric per-channel INT8 weight-only"
    operations = Counter(
        operation.type
        for function in package.get_spec().mlProgram.functions.values()
        for block in function.block_specializations.values()
        for operation in block.operations
    )
    compressed = {kind: count for kind, count in operations.items() if kind.startswith("constexpr_") and
                  ("dequantize" in kind or "shift_scale" in kind)}
    if not compressed:
        raise ValueError("No weight dequantization operations found in the output.")
    package.save(str(args.output))
    print(f"Saved {args.output} with {compressed}")


if __name__ == "__main__":
    main()
