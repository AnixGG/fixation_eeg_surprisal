#!/usr/bin/env python3
"""Complete exactly nm000279/v1.0.0 from a pinned manifest; verify every file.

Only absent or checksum-invalid targets are installed. Invalid originals are
copied to the run's preserved_originals directory before atomic replacement.
Staging .part downloads resume across curl failures; originals are never used
as an unverified byte prefix. Previous audits are not modified.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import shutil
import subprocess
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE = "https://data.nemar.org/nm000279/v1.0.0/"
PRINT = threading.Lock()


def log(x):
    with PRINT:
        timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
        print(timestamp, x, flush=True)


def checksum(path, algorithm):
    if algorithm == "sha256":
        digest = hashlib.sha256()
    elif algorithm == "git":
        digest = hashlib.sha1()
        digest.update(f"blob {path.stat().st_size}\0".encode())
    else:
        raise ValueError(algorithm)
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def inspect(root, r):
    path = root / r["path"]
    if not path.exists():
        return {"path": r["path"], "status": "missing", "expected_size": r["size"]}
    size = path.stat().st_size
    if size != r["size"]:
        return {
            "path": r["path"],
            "status": "size_mismatch",
            "actual_size": size,
            "expected_size": r["size"],
        }
    actual = checksum(path, r["checksum_algorithm"])
    return {
        "path": r["path"],
        "status": "verified" if actual == r["checksum"] else "checksum_mismatch",
        "actual_size": size,
        "expected_size": r["size"],
        "actual_checksum": actual,
        "expected_checksum": r["checksum"],
        "mtime_ns": path.stat().st_mtime_ns,
    }


def writej(p, x):
    temp = p.with_suffix(p.suffix + ".writing")
    content = json.dumps(x, ensure_ascii=False, indent=2)
    temp.write_text(content + "\n")
    temp.replace(p)


def install_file(part, target, out, rel):
    backup = None
    if target.exists():
        backup = out / "preserved_originals" / rel
        backup.parent.mkdir(parents=True, exist_ok=True)
        if backup.exists():
            raise FileExistsError(backup)
        shutil.copy2(target, backup)
    target.parent.mkdir(parents=True, exist_ok=True)
    part.replace(target)
    return backup


def download_part(url, part):
    cmd = [
        "curl",
        "-L",
        "--fail",
        "--silent",
        "--show-error",
        "--continue-at",
        "-",
        "--connect-timeout",
        "20",
        "--max-time",
        "120",
        "--speed-limit",
        "8192",
        "--speed-time",
        "45",
        "--output",
        str(part),
        url,
    ]
    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    return result


def fetch(root, out, r):
    relative_path = r["path"]
    target = root / relative_path
    part = out / "staging" / Path(relative_path + ".part")
    part.parent.mkdir(parents=True, exist_ok=True)
    url = r.get("bytes_url") or r["url"]
    assert url.startswith(BASE), url
    expected_size = r["size"]
    for attempt in range(1, 9):
        if part.exists() and part.stat().st_size > expected_size:
            new_name = part.name + f".oversize-{attempt}"
            part.rename(part.with_name(new_name))
        if not part.exists() or part.stat().st_size != expected_size:
            result = download_part(url, part)
            if result.returncode:
                message = result.stderr.strip()[:250]
                log(f"RETRY {attempt} {relative_path}: curl{result.returncode} {message}")
                if result.returncode == 33 and part.exists():
                    new_name = part.name + f".range-unsupported-{attempt}"
                    part.rename(part.with_name(new_name))
                time.sleep(min(2 * attempt, 10))
                continue
        if not part.exists() or part.stat().st_size != expected_size:
            log(f"RETRY {attempt} {relative_path}: unexpected downloaded size")
            continue
        digest = checksum(part, r["checksum_algorithm"])
        if digest != r["checksum"]:
            new_name = part.name + f".checksum-failed-{attempt}"
            part.rename(part.with_name(new_name))
            log(f"RETRY {attempt} {relative_path}: checksum mismatch")
            continue
        backup = install_file(part, target, out, relative_path)
        log("INSTALLED " + relative_path)
        return {
            "path": relative_path,
            "status": "installed_verified",
            "size": r["size"],
            "checksum_algorithm": r["checksum_algorithm"],
            "checksum": digest,
            "preserved_original": str(backup) if backup else None,
        }
    raise RuntimeError("Download failed after 8 attempts: " + relative_path)


def download_files(root, out, todo, jobs):
    installed = []
    errors = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {}
        for entry in todo:
            task = pool.submit(fetch, root, out, entry)
            futures[task] = entry

        for future in as_completed(futures):
            try:
                installed.append(future.result())
            except Exception as err:
                errors.append({"path": futures[future]["path"], "error": str(err)})
                log("ERROR " + str(err))
            writej(
                out / "download_progress.json",
                {"installed": installed, "errors": errors, "requested": len(todo)},
            )
    return installed, errors


def read_manifest(manifest):
    rows = json.loads(manifest.read_text())
    assert isinstance(rows, list)
    paths = {entry["path"] for entry in rows}
    assert len(paths) == len(rows)
    for entry in rows:
        path = Path(entry["path"])
        assert not path.is_absolute() and ".." not in path.parts
        assert entry["checksum_algorithm"] in ["git", "sha256"]
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest", type=Path, default=Path(__file__).with_name("nemar_manifest.json")
    )
    parser.add_argument(
        "--destination", type=Path, default=ROOT / "data/local/data.nemar.org/nm000279/v1.0.0"
    )
    parser.add_argument("--out", type=Path, default=ROOT / "data/download_state")
    parser.add_argument("--jobs", type=int, default=4, choices=range(1, 9))
    args = parser.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    root = args.destination.resolve()
    root.mkdir(parents=True, exist_ok=True)
    rows = read_manifest(args.manifest)
    lock = (out / "download.lock").open("a+")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if (out / "completion.json").exists():
        raise FileExistsError("Completed run exists; use a new --out")
    shutil.copyfile(args.manifest, out / "manifest.json")
    log("VERIFYING all existing manifest files")
    before = [inspect(root, entry) for entry in rows]
    writej(out / "verification_before.json", before)
    todo = []
    for entry, check in zip(rows, before):
        if check["status"] != "verified":
            todo.append(entry)
    required_bytes = sum(entry["size"] for entry in todo)
    before_counts = Counter(check["status"] for check in before)
    log(f"PLAN {dict(before_counts)}; download at most {required_bytes / 1e9:.3f} GB")
    if shutil.disk_usage(root).free < required_bytes + 1024**3:
        raise RuntimeError("Not enough disk space including 1 GiB reserve")
    start = time.monotonic()
    installed, errors = download_files(root, out, todo, args.jobs)
    after = [inspect(root, entry) for entry in rows]
    writej(out / "verification_after.json", after)
    changed_files = []
    for prev, curr in zip(before, after):
        if prev["status"] != "verified":
            continue
        if curr["status"] != "verified" or prev["mtime_ns"] != curr.get("mtime_ns"):
            changed_files.append(prev["path"])
    after_counts = Counter(check["status"] for check in after)
    preserved = [entry for entry in installed if entry["preserved_original"]]
    result = {
        "dataset": "nm000279",
        "version": "v1.0.0",
        "manifest_url": BASE + "manifest.json",
        "manifest_sha256": checksum(out / "manifest.json", "sha256"),
        "destination": str(root),
        "manifest_files": len(rows),
        "expected_bytes": sum(entry["size"] for entry in rows),
        "before_counts": dict(before_counts),
        "after_counts": dict(after_counts),
        "installed_files": len(installed),
        "installed_payload_bytes": sum(entry["size"] for entry in installed),
        "errors": errors,
        "previously_good_files_changed": changed_files,
        "preserved_originals": preserved,
        "elapsed_download_and_final_verify_s": time.monotonic() - start,
        "script_sha256": checksum(Path(__file__), "sha256"),
    }
    writej(out / "completion.json", result)
    log("FINISH " + json.dumps(result, ensure_ascii=False))
    assert (
        not errors and not changed_files and all(entry["status"] == "verified" for entry in after)
    )


if __name__ == "__main__":
    main()
