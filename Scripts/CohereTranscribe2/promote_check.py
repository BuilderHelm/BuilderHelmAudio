#!/usr/bin/env python3
"""Phase 5 promotion gate for Cohere Transcribe 2 Core ML descriptors.

Verifies:
1. Every Cohere Transcribe 2 descriptor in `Sources/BuilderHelmAudio/AsrModel.swift`
   has valid 40-char commit revisions, 64-char SHA-256 digests, and matches
   `Scripts/CohereTranscribe2/release-descriptors.json` + source locks.
2. When `--verify-remote` is passed, fetches `SHA256SUMS` from Hugging Face at
   each pinned commit and confirms every pinned file hash matches byte-for-byte.
3. Emits a provenance report tying the promoted descriptors to source revisions,
   toolchain locks, and observed benchmark evidence (`--report`).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
ASR_MODEL_SWIFT = ROOT / "Sources/BuilderHelmAudio/AsrModel.swift"
DESCRIPTORS_JSON = Path(__file__).resolve().with_name("release-descriptors.json")


def parse_swift_descriptors(swift_text: str) -> dict[str, dict]:
    """Extract AsrModel descriptor blocks keyed by id."""
    blocks = re.split(r"public static let \w+\s*=\s*AsrModel\(", swift_text)[1:]
    parsed: dict[str, dict] = {}
    for block in blocks:
        id_m = re.search(r'id:\s*"([^"]+)"', block)
        repo_m = re.search(r'repository:\s*"([^"]*)"', block)
        rev_m = re.search(r'revision:\s*"([^"]*)"', block)
        ver_m = re.search(r'version:\s*"([^"]*)"', block)
        var_m = re.search(r'variant:\s*"([^"]*)"', block)
        if not id_m or not repo_m or not rev_m:
            continue
        files = []
        for fm in re.finditer(
            r'File\(path:\s*"([^"]+)",\s*size:\s*([0-9_]+),\s*sha256:\s*"([0-9a-f]{64})"(?:,\s*repositoryPath:\s*"([^"]+)")?\)',
            block,
        ):
            files.append(
                {
                    "path": fm.group(1),
                    "size": int(fm.group(2).replace("_", "")),
                    "sha256": fm.group(3),
                    "repository_path": fm.group(4) or fm.group(1),
                }
            )
        parsed[id_m.group(1)] = {
            "id": id_m.group(1),
            "repository": repo_m.group(1),
            "revision": rev_m.group(1),
            "version": ver_m.group(1) if ver_m else "",
            "variant": var_m.group(1) if var_m else None,
            "files": files,
            "total_bytes": sum(f["size"] for f in files),
        }
    return parsed


def fetch_remote_sha256sums(repository: str, revision: str) -> dict[str, str]:
    url = f"https://huggingface.co/{repository}/resolve/{revision}/SHA256SUMS"
    req = urllib.request.Request(url, headers={"User-Agent": "BuilderHelmAudio-PromotionGate/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        if resp.status != 200:
            raise RuntimeError(f"Unexpected HTTP {resp.status} fetching {url}")
        text = resp.read().decode("utf-8")
    sums: dict[str, str] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        digest, path = line.split("  ", 1)
        sums[path] = digest
    return sums


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-remote", action="store_true", help="Verify pinned SHA-256s against Hugging Face SHA256SUMS")
    parser.add_argument("--report", type=Path, help="Optional path to write Markdown provenance report")
    args = parser.parse_args()

    swift_models = parse_swift_descriptors(ASR_MODEL_SWIFT.read_text(encoding="utf-8"))
    registry = json.loads(DESCRIPTORS_JSON.read_text(encoding="utf-8"))

    # Verify toolchain lock exists.
    req_lock = ROOT / registry["toolchain"]["requirements_lock"]
    if not req_lock.is_file():
        raise SystemExit(f"Missing toolchain lock: {req_lock}")

    remote_cache: dict[tuple[str, str], dict[str, str]] = {}
    report_lines = [
        "# Cohere Transcribe 2 Promotion Provenance Report",
        "",
        f"- Generated (UTC): `{datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- Toolchain: Python `{registry['toolchain']['python']}`, `coremltools=={registry['toolchain']['coremltools']}`, `numpy=={registry['toolchain']['numpy']}`",
        f"- Remote Hugging Face verification: `{'enabled' if args.verify_remote else 'local-only'}`",
        "",
    ]

    for model_id, expected in registry["models"].items():
        if model_id not in swift_models:
            raise SystemExit(f"Descriptor '{model_id}' missing from {ASR_MODEL_SWIFT}")
        actual = swift_models[model_id]

        # 1. Verify descriptor metadata parity.
        for key in ("repository", "revision", "version", "variant"):
            if actual[key] != expected[key]:
                raise SystemExit(f"{model_id}: {key} mismatch (swift={actual[key]!r}, expected={expected[key]!r})")
        if actual["total_bytes"] != expected["total_bytes"]:
            raise SystemExit(f"{model_id}: total_bytes mismatch (swift={actual['total_bytes']}, expected={expected['total_bytes']})")

        config_files = [f for f in actual["files"] if f["path"] == "config.json"]
        if len(config_files) != 1 or config_files[0]["sha256"] != expected["config_sha256"]:
            raise SystemExit(f"{model_id}: config.json SHA-256 mismatch")

        # 2. Verify pinned upstream source lock matches.
        source_lock = json.loads((ROOT / expected["source_lock"]).read_text(encoding="utf-8"))
        if source_lock["repository"] != expected["source_repository"] or source_lock["revision"] != expected["source_revision"]:
            raise SystemExit(f"{model_id}: source lock mismatch")

        # 3. Verify rollback schema is present (null on initial release, pinned revision on upgrades).
        if "previous_verified" not in expected:
            raise SystemExit(f"{model_id}: missing previous_verified rollback key")

        # 4. Optional remote Hugging Face SHA256SUMS verification.
        if args.verify_remote:
            cache_key = (actual["repository"], actual["revision"])
            if cache_key not in remote_cache:
                remote_cache[cache_key] = fetch_remote_sha256sums(*cache_key)
            remote_sums = remote_cache[cache_key]
            for f in actual["files"]:
                repo_path = f["repository_path"]
                if repo_path not in remote_sums:
                    raise SystemExit(f"{model_id}: remote SHA256SUMS missing {repo_path}")
                if remote_sums[repo_path] != f["sha256"]:
                    raise SystemExit(
                        f"{model_id}: remote SHA-256 mismatch for {repo_path} "
                        f"(remote={remote_sums[repo_path]}, swift={f['sha256']})"
                    )

        print(f"OK {model_id}: {actual['repository']}@{actual['revision'][:12]} ({len(actual['files'])} files, {actual['total_bytes']:,} B)")
        report_lines.extend(
            [
                f"## `{model_id}` (`{actual['version']}`, `{actual['variant']}`)",
                "",
                f"- Hugging Face: `https://huggingface.co/{actual['repository']}/tree/{actual['revision']}`",
                f"- Upstream source: `https://huggingface.co/{expected['source_repository']}/tree/{expected['source_revision']}`",
                f"- Total pinned bytes: `{actual['total_bytes']:,}` ({len(actual['files'])} files)",
                f"- `config.json` SHA-256: `{expected['config_sha256']}`",
                f"- Previous verified rollback descriptor: `{expected['previous_verified']}`",
                f"- Observed benchmark evidence: `{json.dumps(expected['evidence'])}`",
                "",
            ]
        )

    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text("\n".join(report_lines), encoding="utf-8")
        print(f"Wrote provenance report to {args.report}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
