"""Fetch the 32 benchmark training MAT files from the authors' OSF Features folders."""

import argparse
import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


def verify(path, entry):
    size = path.stat().st_size
    if size != entry["size"]:
        raise ValueError(f"Unexpected size: {path}")
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != entry["sha256"]:
        raise ValueError(f"Content differs from the audited train export: {path}")


def download(entry, target):
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        payload = Path(folder) / target.name
        remote = "osfstorage/Features/" + target.name
        command = ["osf", "-p", entry["project"], "fetch", remote, str(payload)]
        subprocess.run(command, check=True)
        verify(payload, entry)
        payload.replace(target)


def main():
    folder = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=folder / "local/data/train")
    parser.add_argument(
        "--verify-only", action="store_true", help="Check local files without contacting OSF"
    )
    args = parser.parse_args()
    manifest = Path(__file__).with_name("train_files.json")
    entries = json.loads(manifest.read_text())
    destination = args.destination
    if not args.verify_only:
        destination.mkdir(parents=True, exist_ok=True)
    for entry in entries:
        target = destination / entry["name"]
        if target.exists() or args.verify_only:
            verify(target, entry)
        else:
            download(entry, target)
        print("Verified", target.name, flush=True)


if __name__ == "__main__":
    main()
