"""fetch_nuclear_data.py: a library lands complete and readable, or not at all."""

import hashlib
import io
import tarfile
from pathlib import Path

import fetch_nuclear_data as fetch


def make_archive(tmp_path: Path) -> tuple[str, str]:
    """A tiny .tar.xz shaped like an OpenMC library; returns its file:// URL and SHA-256."""
    path = tmp_path / "lib.tar.xz"
    with tarfile.open(path, "w:xz") as archive:
        for name, data in [
            ("lib-hdf5/cross_sections.xml", b"<cross_sections/>"),
            ("lib-hdf5/neutron/U235.h5", b"u235"),
        ]:
            info = tarfile.TarInfo(name)
            info.size = len(data)
            info.mode = 0o640  # not world-readable, as in the real archives
            archive.addfile(info, io.BytesIO(data))
    return path.as_uri(), hashlib.sha256(path.read_bytes()).hexdigest()


def test_unpacks_readable_library_at_the_top_then_skips(tmp_path: Path) -> None:
    url, sha = make_archive(tmp_path)
    dest = tmp_path / "data"

    assert fetch.fetch(dest, url, sha) == 0
    assert (dest / "cross_sections.xml").read_bytes() == b"<cross_sections/>"
    assert (dest / "neutron" / "U235.h5").stat().st_mode & 0o004
    assert not (dest / fetch.PARTIAL_DIR).exists()

    (dest / "neutron" / "U235.h5").unlink()  # a second run must not download again
    assert fetch.fetch(dest, url, sha) == 0
    assert not (dest / "neutron" / "U235.h5").exists()


def test_bad_checksum_leaves_no_library(tmp_path: Path) -> None:
    url, _ = make_archive(tmp_path)
    dest = tmp_path / "data"

    assert fetch.fetch(dest, url, "0" * 64) == 1
    assert not (dest / "cross_sections.xml").exists()
    assert not (dest / fetch.PARTIAL_DIR).exists()


def test_refuses_to_mix_libraries(tmp_path: Path) -> None:
    url, sha = make_archive(tmp_path)
    dest = tmp_path / "data"
    assert fetch.fetch(dest, url, sha) == 0

    assert fetch.fetch(dest, "https://example.org/other.tar.xz", "") == 1
