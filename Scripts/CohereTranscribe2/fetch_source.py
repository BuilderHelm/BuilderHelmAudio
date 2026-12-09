"""Fetch and verify the pinned official Cohere Nano checkpoint and fixtures."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
from urllib.parse import quote
from urllib.request import urlopen


def matches(path: Path, expected: dict) -> bool:
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    with path.open("rb") as source:
        if "sha256" in expected:
            return hashlib.file_digest(source, "sha256").hexdigest() == expected["sha256"]
        digest = hashlib.sha1(f"blob {expected['size']}\0".encode(), usedforsecurity=False)
        return hashlib.file_digest(source, lambda: digest).hexdigest() == expected["git_blob_sha1"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--lock", type=Path, default=Path(__file__).with_name("source.lock.json"))
    args = parser.parse_args()
    lock = json.loads(args.lock.read_text())
    source_url = f"https://huggingface.co/{lock['repository']}/resolve/{lock['revision']}"

    def fetch(relative_path: str, expected: dict) -> None:
        target = args.directory / relative_path
        if matches(target, expected):
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        pending = target.with_name(f"{target.name}.download")
        try:
            with urlopen(f"{source_url}/{quote(relative_path)}", timeout=60) as response:
                with pending.open("wb") as destination:
                    shutil.copyfileobj(response, destination, length=1024 * 1024)
            if not matches(pending, expected):
                raise ValueError(f"Size or digest mismatch for {relative_path}")
            pending.replace(target)
        finally:
            pending.unlink(missing_ok=True)

    with ThreadPoolExecutor(max_workers=6) as workers:
        tasks = [workers.submit(fetch, name, expected) for name, expected in lock["files"].items()]
        for task in tasks:
            task.result()
    print(f"Verified {len(lock['files'])} files at {lock['revision']}")


if __name__ == "__main__":
    main()
