"""Reusable Core ML conversion, W8A8 quantization, compilation, and provenance utilities."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

CONVERSION_REPOSITORY = "https://github.com/BuilderHelm/BuilderHelmAudio"
COREML_AUTHOR = "BuilderHelm"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_sha256(path: Path, expected: str) -> tuple[int, str]:
    if not path.is_file():
        raise FileNotFoundError(f"Missing required upstream file: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise RuntimeError(f"SHA-256 mismatch for {path.name}: got {actual}, expected {expected}")
    return path.stat().st_size, actual


def ensure_xcode_developer_dir() -> None:
    if Path("/Applications/Xcode.app/Contents/Developer").exists() and "DEVELOPER_DIR" not in os.environ:
        os.environ["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"


def git_revision(repo_root: Path, allow_dirty: bool = False) -> str:
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=repo_root, check=True, capture_output=True, text=True
    ).stdout.strip()
    if not allow_dirty:
        dirty = subprocess.run(
            ["git", "status", "--porcelain"], cwd=repo_root, check=True, capture_output=True, text=True
        ).stdout.strip()
        if dirty:
            raise RuntimeError("Refusing to record provenance from a dirty converter checkout (use --allow-dirty)")
    return head


def _cmd_out(cmd: list[str]) -> str | None:
    try:
        r = subprocess.run(cmd, check=True, capture_output=True, text=True)
        return (r.stdout.strip() or r.stderr.strip()) or None
    except Exception:
        return None


def environment_info(package_names: Sequence[str]) -> dict[str, Any]:
    pkgs: dict[str, str] = {}
    for name in package_names:
        try:
            pkgs[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pkgs[name] = "not-installed"
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "macos": _cmd_out(["sw_vers", "-productVersion"]),
        "xcode": _cmd_out(["xcodebuild", "-version"]),
        "coremlcompiler": _cmd_out(["xcrun", "--find", "coremlcompiler"]),
        "packages": pkgs,
    }


def save_mlpackage(
    mlmodel: Any,
    path: Path,
    *,
    license_name: str,
    version: str,
    description: str,
    metadata: dict[str, str],
) -> Path:
    mlmodel.author = COREML_AUTHOR
    mlmodel.license = license_name
    mlmodel.version = version
    mlmodel.short_description = description
    mlmodel.user_defined_metadata.update(metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    mlmodel.save(str(path))
    return path


def compile_mlpackage(
    mlpackage: Path,
    out_dir: Path,
    *,
    platform_name: str = "iOS",
    deployment_target: str = "17.0",
) -> Path:
    ensure_xcode_developer_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "xcrun",
        "coremlcompiler",
        "compile",
        str(mlpackage),
        str(out_dir),
        "--platform",
        platform_name,
        "--deployment-target",
        deployment_target,
    ]
    print("Compiling:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)
    return out_dir / mlpackage.name.replace(".mlpackage", ".mlmodelc")


def quantize_w8a8(
    mlmodel: Any,
    sample_data: Sequence[dict[str, Any]],
    *,
    weight_mode: str = "linear",
    act_op_types: Sequence[str] = ("linear", "conv"),
) -> Any:
    """Apply iOS 17+ ANE-compatible W8A8 linear quantization (INT8 weights + INT8 activations on linear/conv)."""
    import coremltools.optimize.coreml as cto

    # 1. Per-channel INT8 weight quantization (linear affine matches constexpr_affine_dequantize)
    w_cfg = cto.OptimizationConfig(
        global_config=cto.OpLinearQuantizerConfig(
            mode=weight_mode,
            dtype="int8",
            granularity="per_channel",
        )
    )
    q_model = cto.linear_quantize_weights(mlmodel, config=w_cfg)

    # 2. Symmetric INT8 activation quantization scoped to linear/conv ops (preserves softmax/RoPE/LayerNorm/masks in FP16)
    act_op_cfg = cto.experimental.OpActivationLinearQuantizerConfig(mode="linear_symmetric")
    a_cfg = cto.OptimizationConfig(op_type_configs={op: act_op_cfg for op in act_op_types})
    q_model = cto.experimental.linear_quantize_activations(
        q_model,
        config=a_cfg,
        sample_data=list(sample_data),
    )
    return q_model


def collect_artifacts(release_dir: Path, exclude_names: Iterable[str] = ("provenance.json",)) -> list[dict[str, Any]]:
    excluded = set(exclude_names)
    artifacts = []
    for p in sorted(release_dir.rglob("*")):
        if p.is_file() and p.name not in excluded:
            artifacts.append(
                {
                    "path": p.relative_to(release_dir).as_posix(),
                    "size": p.stat().st_size,
                    "sha256": sha256_file(p),
                }
            )
    return artifacts


def write_provenance(
    release_dir: Path,
    *,
    license_name: str,
    source_repository: str,
    source_revision: str,
    source_files: list[dict[str, Any]],
    conversion_revision: str,
    conversion_details: dict[str, Any],
    package_names: Sequence[str],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    artifacts = collect_artifacts(release_dir)
    provenance = {
        "schema_version": 1,
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "license": license_name,
        "source": {
            "repository": source_repository,
            "revision": source_revision,
            "files": source_files,
        },
        "conversion": {
            "repository": CONVERSION_REPOSITORY,
            "revision": conversion_revision,
            **conversion_details,
        },
        "environment": environment_info(package_names),
        "artifacts": artifacts,
    }
    (release_dir / "provenance.json").write_text(
        json.dumps(provenance, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return provenance, artifacts


def print_swift_manifest(label: str, artifacts: list[dict[str, Any]], predicate) -> None:
    entries = [a for a in artifacts if predicate(a["path"])]
    print(f"\nSwift manifest entries ({label}):")
    for a in entries:
        print(f'.init(path: "{a["path"]}", size: {a["size"]}, sha256: "{a["sha256"]}"),')
    print(f"Total {label} runtime files: {len(entries)}, bytes: {sum(a['size'] for a in entries):,}")


def predict_mlpackage_isolated(mlpackage: Path, inputs: dict[str, Any], compute_unit: str = "ALL") -> dict[str, Any]:
    """Run coremltools MLModel.predict() in a clean child process to avoid macOS pybind11/GCD GIL crashes."""
    import tempfile
    import numpy as np

    with tempfile.TemporaryDirectory(prefix="cm-predict-") as td:
        in_npz = Path(td) / "in.npz"
        out_npz = Path(td) / "out.npz"
        np.savez(in_npz, **inputs)
        worker = (
            "import sys, numpy as np, coremltools as ct\n"
            "cu = getattr(ct.ComputeUnit, sys.argv[4])\n"
            "m = ct.models.MLModel(sys.argv[1], compute_units=cu)\n"
            "inp = dict(np.load(sys.argv[2]))\n"
            "out = m.predict(inp)\n"
            "np.savez(sys.argv[3], **{k: np.asarray(v) for k, v in out.items()})\n"
        )
        subprocess.run(
            [sys.executable, "-c", worker, str(mlpackage), str(in_npz), str(out_npz), compute_unit],
            check=True,
        )
        return dict(np.load(out_npz))


def quantize_w8a8_mlpackage_isolated(
    fp16_mlpackage: Path,
    out_mlpackage: Path,
    sample_data: Sequence[dict[str, Any]],
    *,
    license_name: str,
    version: str,
    description: str,
    metadata: dict[str, str],
    weight_mode: str = "linear",
    act_op_types: Sequence[str] = ("linear", "conv"),
) -> Path:
    """Apply W8A8 weight + activation quantization in an isolated child process (crash-safe on macOS)."""
    import tempfile
    import numpy as np

    out_mlpackage.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cm-w8a8-") as td:
        td_path = Path(td)
        samples_dir = td_path / "samples"
        samples_dir.mkdir()
        for i, s in enumerate(sample_data):
            np.savez(samples_dir / f"{i:03d}.npz", **s)
        meta_json = td_path / "meta.json"
        meta_json.write_text(
            json.dumps(
                {
                    "license_name": license_name,
                    "version": version,
                    "description": description,
                    "metadata": metadata,
                    "weight_mode": weight_mode,
                    "act_op_types": list(act_op_types),
                    "author": COREML_AUTHOR,
                }
            ),
            encoding="utf-8",
        )
        worker = (
            "import json, sys\n"
            "from pathlib import Path\n"
            "import numpy as np\n"
            "import coremltools as ct\n"
            "import coremltools.optimize.coreml as cto\n"
            "fp16_path, out_path, samples_dir, meta_path = sys.argv[1:5]\n"
            "meta = json.loads(Path(meta_path).read_text())\n"
            "samples = [dict(np.load(p)) for p in sorted(Path(samples_dir).glob('*.npz'))]\n"
            "m = ct.models.MLModel(fp16_path, compute_units=ct.ComputeUnit.ALL)\n"
            "w_cfg = cto.OptimizationConfig(\n"
            "    global_config=cto.OpLinearQuantizerConfig(mode=meta['weight_mode'], dtype='int8', granularity='per_channel')\n"
            ")\n"
            "q = cto.linear_quantize_weights(m, config=w_cfg)\n"
            "act_op_cfg = cto.experimental.OpActivationLinearQuantizerConfig(mode='linear_symmetric')\n"
            "a_cfg = cto.OptimizationConfig(op_type_configs={op: act_op_cfg for op in meta['act_op_types']})\n"
            "q = cto.experimental.linear_quantize_activations(q, config=a_cfg, sample_data=samples)\n"
            "q.author = meta['author']\n"
            "q.license = meta['license_name']\n"
            "q.version = meta['version']\n"
            "q.short_description = meta['description']\n"
            "q.user_defined_metadata.update(meta['metadata'])\n"
            "q.save(out_path)\n"
        )
        subprocess.run(
            [sys.executable, "-c", worker, str(fp16_mlpackage), str(out_mlpackage), str(samples_dir), str(meta_json)],
            check=True,
        )
    return out_mlpackage
