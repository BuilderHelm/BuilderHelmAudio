#!/usr/bin/env python3
"""Build a pinned, provenance-carrying BuilderHelm Community-1 Core ML release."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

from provenance import (
    UPSTREAM_REPOSITORY,
    build_manifest,
    require_commit_sha,
    require_disjoint_paths,
    sha256_file,
    verified_git_revision,
    write_manifest,
)

UPSTREAM_REVISION_DEFAULT = "3533c8cf8e369892e6b79ff1bf80f7b0286a54ee"

PACKAGE_RENAMES = {
    "segmentation-community-1": "Segmentation",
    "fbank-community-1": "FBank",
    "embedding-community-1": "Embedding",
    "plda_rho-community-1": "PldaRho",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True, help="Downloaded upstream Community-1 directory")
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--upstream-revision", default=UPSTREAM_REVISION_DEFAULT)
    parser.add_argument("--selective-fp16", action="store_true", default=False,
                        help="Also convert Segmentation and PldaRho to selective FP16 (default keeps them FP32 for ANE speed)")
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    upstream_revision = require_commit_sha(args.upstream_revision, "upstream revision")
    script_dir = Path(__file__).resolve().parent
    repo_root = script_dir.parents[1]
    conversion_revision = verified_git_revision(repo_root, allow_dirty=args.allow_dirty)

    work_dir = args.work_dir.resolve()
    release_dir = args.release_dir.resolve()
    require_disjoint_paths(work_dir, release_dir)
    if work_dir.exists():
        shutil.rmtree(work_dir)
    if release_dir.exists():
        shutil.rmtree(release_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    release_dir.mkdir(parents=True, exist_ok=True)

    converted_dir = work_dir / "converted"
    compiled_dir = work_dir / "compiled"

    convert_cmd = [
        sys.executable,
        "convert-coreml.py",
        "--model-root",
        str(args.model_root.resolve()),
        "--output-dir",
        str(converted_dir),
        "--source-revision",
        upstream_revision,
        "--conversion-revision",
        conversion_revision,
    ]
    if args.selective_fp16:
        convert_cmd.append("--selective-fp16")
    if args.allow_dirty:
        convert_cmd.append("--allow-dirty")

    compile_cmd = [
        sys.executable,
        "compile-coreml.py",
        "--input-dir",
        str(converted_dir),
        "--output-dir",
        str(compiled_dir),
        "--platform",
        "iOS",
        "--deployment-target",
        "17.0",
    ]

    env = os.environ.copy()
    if Path("/Applications/Xcode.app/Contents/Developer").exists() and "DEVELOPER_DIR" not in env:
        env["DEVELOPER_DIR"] = "/Applications/Xcode.app/Contents/Developer"
        os.environ["DEVELOPER_DIR"] = env["DEVELOPER_DIR"]
    env.setdefault("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1")

    print("Running:", " ".join(convert_cmd))
    subprocess.run(convert_cmd, cwd=script_dir, env=env, check=True)
    print("Running:", " ".join(compile_cmd))
    subprocess.run(compile_cmd, cwd=script_dir, env=env, check=True)

    packages_dir = release_dir / "mlpackages"
    packages_dir.mkdir(parents=True, exist_ok=True)
    for src_stem, dst_stem in PACKAGE_RENAMES.items():
        shutil.copytree(compiled_dir / f"{src_stem}.mlmodelc", release_dir / f"{dst_stem}.mlmodelc")
        shutil.copytree(converted_dir / f"{src_stem}.mlpackage", packages_dir / f"{dst_stem}.mlpackage")

    # Copy PLDA JSON parameters required by OfflineDiarizer.
    resources_dir = converted_dir / "resources"
    for json_file in sorted(resources_dir.glob("*.json")):
        shutil.copy2(json_file, release_dir / json_file.name)

    (release_dir / "NOTICE.md").write_text(
        "# Attribution & License Notice\n\n"
        "This Core ML model bundle is derived from:\n\n"
        f"- **Upstream model:** `{UPSTREAM_REPOSITORY}` (revision `{upstream_revision}`)\n"
        "- **Upstream license:** CC-BY-4.0 (https://creativecommons.org/licenses/by/4.0/)\n"
        "- **Upstream authors:** pyannote / Hervé Bredin and contributors\n"
        "- **Conversion pipeline:** BuilderHelmAudio `Scripts/Community1` (adapted from FluidInference/mobius under Apache-2.0)\n",
        encoding="utf-8",
    )
    (release_dir / "README.md").write_text(
        "---\n"
        "license: cc-by-4.0\n"
        "tags:\n"
        "  - coreml\n"
        "  - speaker-diarization\n"
        "  - pyannote\n"
        "  - builderhelm\n"
        "---\n\n"
        "# BuilderHelm Speaker Diarization Community-1 (Core ML)\n\n"
        f"Core ML conversion of [`{UPSTREAM_REPOSITORY}`](https://huggingface.co/{UPSTREAM_REPOSITORY}) "
        f"pinned to revision `{upstream_revision}` for BuilderHelmAudio.\n\n"
        "## Included Artifacts\n\n"
        "- `Segmentation.mlmodelc` — FP32 powerset speaker segmentation (iOS 17+ / macOS 14+)\n"
        "- `FBank.mlmodelc` — FP32 Kaldi-compatible filterbank frontend\n"
        "- `Embedding.mlmodelc` — selective FP16 WeSpeaker embedding extractor\n"
        "- `PldaRho.mlmodelc` — FP32 PLDA rho projection\n"
        "- `plda-parameters.json` — Float32 PLDA / x-vector transform tensors\n"
        "- `mlpackages/` — uncompiled `.mlpackage` sources\n"
        "- `provenance.json` — full SHA-256 input & output manifest\n",
        encoding="utf-8",
    )

    manifest = build_manifest(
        model_root=args.model_root.resolve(),
        release_root=release_dir,
        upstream_repository=UPSTREAM_REPOSITORY,
        upstream_revision=upstream_revision,
        conversion_revision=conversion_revision,
        commands=[convert_cmd, compile_cmd],
    )
    write_manifest(manifest, release_dir / "provenance.json")

    print("\nSwift Community1Assets file entries (21 runtime files):")
    runtime_entries = []
    for p in sorted(release_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(release_dir).as_posix()
        if rel.startswith(("Embedding.mlmodelc/", "FBank.mlmodelc/", "PldaRho.mlmodelc/", "Segmentation.mlmodelc/")) or rel == "plda-parameters.json":
            runtime_entries.append((rel, p.stat().st_size, sha256_file(p)))
    for rel, size, digest in runtime_entries:
        print(f'.init(path: "{rel}", size: {size}, sha256: "{digest}"),')
    print(f"Total runtime files: {len(runtime_entries)}, bytes: {sum(s for _, s, _ in runtime_entries)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
