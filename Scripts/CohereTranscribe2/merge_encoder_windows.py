"""Merge INT8 encoder windows into one package that stores their shared weights once.

The 35 s window is the default function, so runtimes that know only one window keep working.
Shorter ones are named after their length, such as `w10`. The `windows` metadata tells
BuilderHelmAudio which ones exist.
"""

import argparse
from pathlib import Path

import coremltools as ct


def stamp(package: Path, windows: list[int]) -> None:
    """Record the window lengths in the model's own metadata, which `save_multifunction` leaves empty."""
    path = package / "Data/com.apple.CoreML/model.mlmodel"
    spec = ct.proto.Model_pb2.Model()
    spec.ParseFromString(path.read_bytes())
    spec.description.metadata.userDefined["windows"] = ",".join(str(seconds) for seconds in sorted(windows))
    path.write_bytes(spec.SerializeToString())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path)
    parser.add_argument("full", type=Path, help="The 35 s INT8 encoder")
    parser.add_argument("--window", nargs=2, action="append", required=True, metavar=("SECONDS", "PACKAGE"))
    args = parser.parse_args()
    if args.output.exists() or args.output.suffix != ".mlpackage":
        parser.error("Output must be a new .mlpackage path.")

    windows = {int(seconds): Path(package) for seconds, package in args.window}
    descriptor = ct.utils.MultiFunctionDescriptor()
    descriptor.add_function(str(args.full), "main", "main")
    for seconds, package in sorted(windows.items()):
        descriptor.add_function(str(package), "main", f"w{seconds}")
    descriptor.default_function_name = "main"
    ct.utils.save_multifunction(descriptor, str(args.output))
    stamp(args.output, [*windows, 35])

    def weights(package: Path) -> int:
        return (package / "Data/com.apple.CoreML/weights/weight.bin").stat().st_size

    grown = weights(args.output) / weights(args.full)
    if grown > 1.01:
        raise ValueError(f"Weights grew {grown:.2f}x, so the windows do not share them. Were they quantized the same way?")
    print(f"Saved {args.output} with windows {sorted([*windows, 35])}, {weights(args.output):,} B of weights")


if __name__ == "__main__":
    main()
