"""Put an OpenMC HDF5 nuclear data library in /nuclear_data, once.

Run by the one-shot `nuclear-data` service in docker-compose.yml before the agent
starts. If cross_sections.xml is already there, it does nothing. Otherwise it
downloads NUCLEAR_DATA_URL (a .tar.xz with the library in one top-level folder),
unpacks it while downloading, checks NUCLEAR_DATA_SHA256, and only then moves the
library into place, so an interrupted or corrupt download never looks complete.

Standard library only, so it runs in a plain Python image.
"""

import hashlib
import os
import shutil
import sys
import tarfile
import urllib.request
from pathlib import Path

SOURCE_FILE = ".source"  # the URL the library came from
PARTIAL_DIR = ".partial"


class HashingReader:
    """Wraps a response: hashes what is read and prints progress."""

    def __init__(self, response, total: int) -> None:
        self.response = response
        self.total = total
        self.read_bytes = 0
        self.sha256 = hashlib.sha256()
        self.next_report = 0.1

    def read(self, size: int = -1) -> bytes:
        data = self.response.read(size)
        self.sha256.update(data)
        self.read_bytes += len(data)
        if self.total and self.read_bytes / self.total >= self.next_report:
            print(f"  {self.read_bytes / self.total:.0%} of {self.total / 1e9:.1f} GB", flush=True)
            self.next_report += 0.1
        return data

    def drain(self) -> None:
        while self.read(1 << 20):
            pass


def strip_top_folder(member: tarfile.TarInfo, dest: str) -> tarfile.TarInfo | None:
    """Drop the archive's top-level folder, so cross_sections.xml lands at the top."""
    parts = Path(member.name).parts
    if len(parts) < 2:
        return None
    member = tarfile.data_filter(member, dest)  # no absolute paths, links out, or devices
    return member.replace(name=str(Path(*parts[1:])), deep=False)


def make_readable(root: Path) -> None:
    """Models run as an unprivileged user, so everything must be world-readable."""
    for path in [root, *root.rglob("*")]:
        path.chmod(0o755 if path.is_dir() else 0o644)


def fetch(dest: Path, url: str, sha256: str) -> int:
    if (dest / "cross_sections.xml").is_file():
        source = dest / SOURCE_FILE
        if source.is_file() and source.read_text().strip() != url:
            print(
                f"{dest} already holds a library from {source.read_text().strip()}, "
                f"not {url}. Give the new library its own volume (NUCLEAR_DATA_VOLUME) "
                "or folder (NUCLEAR_DATA_DIR).",
                file=sys.stderr,
            )
            return 1
        print(f"Nuclear data already in {dest}.")
        return 0

    partial = dest / PARTIAL_DIR
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    print(f"Downloading nuclear data from {url}", flush=True)
    with urllib.request.urlopen(url, timeout=60) as response:
        reader = HashingReader(response, int(response.headers.get("Content-Length") or 0))
        with tarfile.open(fileobj=reader, mode="r|xz") as archive:
            archive.extractall(partial, filter=strip_top_folder)
        reader.drain()  # hash the whole file, including anything after the tar end

    digest = reader.sha256.hexdigest()
    if sha256 and digest != sha256.lower():
        shutil.rmtree(partial)
        print(f"Checksum mismatch: got {digest}, expected {sha256}.", file=sys.stderr)
        return 1
    if not (partial / "cross_sections.xml").is_file():
        shutil.rmtree(partial)
        print("The archive has no cross_sections.xml in its top-level folder.", file=sys.stderr)
        return 1
    if not sha256:
        print(f"No NUCLEAR_DATA_SHA256 set; the download's SHA-256 is {digest}.")

    make_readable(partial)
    for entry in partial.iterdir():
        if entry.name != "cross_sections.xml":
            target = dest / entry.name
            if target.is_dir():  # left over from an interrupted earlier run
                shutil.rmtree(target)
            entry.rename(target)
    (dest / SOURCE_FILE).write_text(url + "\n")
    (dest / SOURCE_FILE).chmod(0o644)
    # Last, so the library only looks complete once everything else is in place.
    (partial / "cross_sections.xml").rename(dest / "cross_sections.xml")
    partial.rmdir()
    dest.chmod(0o755)
    print(f"Nuclear data ready in {dest}.")
    return 0


def main() -> int:
    return fetch(
        Path(os.getenv("NUCLEAR_DATA_DEST", "/nuclear_data")),
        os.environ["NUCLEAR_DATA_URL"],
        os.getenv("NUCLEAR_DATA_SHA256", "").strip(),
    )


if __name__ == "__main__":
    sys.exit(main())
