"""Download the intervention experiments listed in data/manifest.csv."""

import hashlib
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from http.client import HTTPException
from pathlib import Path
from urllib.request import Request, urlopen

import pandas as pd

ATTEMPTS = 6


def read_manifest(data: Path, groups: list[str] | None = None) -> pd.DataFrame:
    """Return the files to download, optionally for some groups only."""
    manifest = pd.read_csv(data / "manifest.csv", dtype={"sha256": str}, keep_default_na=False)
    unknown = set(groups or []) - set(manifest.group)
    if unknown:
        raise ValueError(
            f"Unknown groups {sorted(unknown)}; choose from {sorted(set(manifest.group))}"
        )
    return manifest[manifest.group.isin(groups)] if groups else manifest


def local_path(data: Path, row) -> Path:
    return data / "raw" / row.group / row.file


def is_complete(data: Path, row) -> bool:
    path = local_path(data, row)
    return path.exists() and path.stat().st_size == row.bytes


def verify(path: Path, size: int, sha256: str) -> None:
    """Raise if a file differs from the manifest. NCAR publishes sizes but no checksums."""
    if path.stat().st_size != size:
        raise ValueError(f"{path.name}: {path.stat().st_size} bytes, expected {size}")
    if sha256:
        with path.open("rb") as file:
            found = hashlib.file_digest(file, "sha256").hexdigest()
        if found != sha256:
            raise ValueError(f"{path.name}: checksum mismatch")


def fetch(data: Path, row) -> None:
    """Download one file, resuming a partial copy, and keep it only if it verifies."""
    if is_complete(data, row):
        return
    target = local_path(data, row)
    target.parent.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    for attempt in range(ATTEMPTS):
        try:
            done = part.stat().st_size if part.exists() else 0
            if done < row.bytes:
                headers = {"User-Agent": "teleconn"} | ({"Range": f"bytes={done}-"} if done else {})
                with urlopen(Request(row.url, headers=headers), timeout=60) as response:
                    with part.open("ab" if response.status == 206 else "wb") as file:
                        shutil.copyfileobj(response, file, 1 << 20)
            if part.stat().st_size < row.bytes:
                raise OSError(f"{row.file}: connection closed early")
            try:
                verify(part, row.bytes, row.sha256)
            except ValueError:
                part.unlink()
                raise
            part.replace(target)
            return
        except (OSError, ValueError, HTTPException):
            if attempt == ATTEMPTS - 1:
                raise
            time.sleep(2**attempt)


def download(data: Path, groups: list[str] | None = None, workers: int = 8) -> None:
    """Download every missing file, reporting failures together at the end."""
    rows = [r for r in read_manifest(data, groups).itertuples() if not is_complete(data, r)]
    print(f"{len(rows)} files to download, {sum(r.bytes for r in rows) / 1e9:.1f} GB", flush=True)
    failures = []
    with ThreadPoolExecutor(workers) as pool:
        jobs = {pool.submit(fetch, data, row): row for row in rows}
        for count, job in enumerate(as_completed(jobs), 1):
            if job.exception():
                failures.append(f"{jobs[job].file}: {job.exception()}")
            if count % 50 == 0 or count == len(rows):
                print(f"{count}/{len(rows)} done, {len(failures)} failed", flush=True)
    if failures:
        raise RuntimeError("Run the command again to retry:\n" + "\n".join(failures))
