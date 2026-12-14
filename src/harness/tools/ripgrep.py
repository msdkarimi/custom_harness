import hashlib
import io
import logging
import os
import platform
import shutil
import sys
import tarfile
import tempfile
import urllib.request
import zipfile
from http.client import HTTPException
from pathlib import Path
from typing import Final

logger = logging.getLogger(__name__)

# Version and checksums belong together, so they are code and not settings: .env must not decide what we run.
# Source: the "sha256" of each file on https://github.com/BurntSushi/ripgrep/releases/tag/15.1.0
_VERSION: Final = "15.1.0"
# (system, machine): (target, archive type, sha256 of the archive)
_RELEASES: Final = {
    ("Darwin", "arm64"): (
        "aarch64-apple-darwin", ".tar.gz", "378e973289176ca0c6054054ee7f631a065874a352bf43f0fa60ef079b6ba715"),
    ("Darwin", "x86_64"): (
        "x86_64-apple-darwin", ".tar.gz", "64811cb24e77cac3057d6c40b63ac9becf9082eedd54ca411b475b755d334882"),
    ("Linux", "x86_64"): (
        "x86_64-unknown-linux-musl", ".tar.gz", "1c9297be4a084eea7ecaedf93eb03d058d6faae29bbc57ecdaf5063921491599"),
    ("Linux", "aarch64"): (
        "aarch64-unknown-linux-gnu", ".tar.gz", "2b661c6ef508e902f388e9098d9c4c5aca72c87b55922d94abdba830b4dc885e"),
    ("Windows", "AMD64"): (
        "x86_64-pc-windows-msvc", ".zip", "124510b94b6baa3380d051fdf4650eaa80a302c876d611e9dba0b2e18d87493a"),
    ("Windows", "ARM64"): (
        "aarch64-pc-windows-msvc", ".zip", "00d931fb5237c9696ca49308818edb76d8eb6fc132761cb2a1bd616b2df02f8e"),
}
_URL: Final = "https://github.com/BurntSushi/ripgrep/releases/download/{version}/{name}{archive}"


def find_ripgrep(command: str, *, vendor_dir: Path, auto_install: bool, timeout_secs: float) -> str | None:
    """The path of a ripgrep to run, or None. Order: the virtual environment, the computer, our own copy."""
    venv_bin = str(Path(sys.executable).parent)
    if found := shutil.which(command, path=venv_bin) or shutil.which(command):
        return found

    release = _RELEASES.get((platform.system(), platform.machine()))
    if release is None:
        logger.warning("no ripgrep download for %s %s", platform.system(), platform.machine())
        return None
    target, archive_type, sha256 = release
    program = "rg.exe" if archive_type == ".zip" else "rg"  # Windows releases are zip files
    own = vendor_dir.expanduser() / f"ripgrep-{_VERSION}" / program
    if own.is_file():
        return str(own)
    if not auto_install:
        return None

    name = f"ripgrep-{_VERSION}-{target}"
    logger.info("installing ripgrep %s into %s", _VERSION, own.parent)
    try:
        archive = _download(_URL.format(version=_VERSION, name=name, archive=archive_type), timeout_secs)
        if hashlib.sha256(archive).hexdigest() != sha256:
            logger.error("the ripgrep download has the wrong checksum; it was not installed")
            return None
        _install(_unpack(archive, archive_type, f"{name}/{program}"), own)
    except (OSError, HTTPException, KeyError, tarfile.TarError, zipfile.BadZipFile) as exc:
        logger.warning("could not install ripgrep: %s", exc)  # offline, disk full, unexpected archive
        return None
    return str(own)


def _download(url: str, timeout_secs: float) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout_secs) as response:
        data: bytes = response.read()
    return data


def _unpack(archive: bytes, archive_type: str, member: str) -> bytes:
    """Read one file from the archive. Nothing else in it is written to disk."""
    if archive_type == ".zip":
        with zipfile.ZipFile(io.BytesIO(archive)) as zip_file:
            return zip_file.read(member)  # KeyError if it is missing
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        file = tar.extractfile(member)
        if file is None:
            raise KeyError(member)
        return file.read()


def _install(program: bytes, destination: Path) -> None:
    """Write to a temporary file, then rename: a half-written program can never be run."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=destination.parent)
    try:
        with os.fdopen(handle, "wb") as file:
            file.write(program)
        Path(temporary).chmod(0o755)  # on Windows this changes nothing, and nothing is needed
        Path(temporary).replace(destination)
    finally:
        Path(temporary).unlink(missing_ok=True)