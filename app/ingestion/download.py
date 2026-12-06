"""
The download step: fetch each document of the sources manifest into the
sources folder and check it against the manifest's checksum.

A document comes from the mirror when one is set, and from its origin
address when the mirror does not have it. Either way the file is kept only
if its SHA-256 is the manifest's: a mismatch means the file changed upstream
or on the mirror, which a person must look at, so it fails the step loudly
and is not tried elsewhere. A file already in the folder with the right
checksum is not fetched again.

Files are written beside their final name and renamed into place once they
check out, so the folder never holds a file that has not been verified.
"""

import hashlib
import ipaddress
import socket
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from time import monotonic
from typing import BinaryIO

import httpx

from app.ingestion.manifest import ManifestDocument

# Larger than any document the corpus should hold, and small enough that a
# wrong address cannot fill the disk.
MAX_DOWNLOAD_BYTES = 200 * 1024 * 1024
# For each connect and each read: what a server that has stopped answering
# gets. The whole download has its own limit, since a server can answer a
# byte at a time.
TIMEOUT_SECONDS = 60.0
DOWNLOAD_SECONDS = 15 * 60
MAX_REDIRECTS = 5
_CHUNK_BYTES = 1024 * 1024

# Some publishers refuse a request that names no client.
USER_AGENT = "bilingual-doc-agent-downloader/1.0"


class DownloadError(Exception):
    """One or more documents could not be fetched, or did not check out."""


class _UnavailableError(Exception):
    """This source does not have the file; the next one may."""


class _MismatchError(Exception):
    """The file was fetched and its checksum is not the manifest's."""


def sha256_of(path: Path) -> str:
    """The SHA-256 of a file, read in pieces."""
    digest = hashlib.sha256()
    with path.open("rb") as file:
        while piece := file.read(_CHUNK_BYTES):
            digest.update(piece)
    return digest.hexdigest()


def is_verified(path: Path, document: ManifestDocument) -> bool:
    """Whether the file is there and is the one the manifest lists."""
    return path.is_file() and sha256_of(path) == document.sha256


@dataclass(frozen=True)
class _Source:
    """A place a document can come from: the mirror or its origin."""

    name: str
    # An https:// address, or a file on this machine.
    location: str | Path


def _sources(document: ManifestDocument, mirror: str | None) -> list[_Source]:
    sources: list[_Source] = []
    if mirror is not None:
        if mirror.startswith("https://"):
            location: str | Path = f"{mirror.rstrip('/')}/{document.file_name}"
        else:
            location = Path(mirror).expanduser() / document.file_name
        sources.append(_Source("the mirror", location))
    sources.append(_Source("its origin", document.origin_url))
    return sources


def _write_capped(pieces: Iterable[bytes], out: BinaryIO) -> None:
    """
    Write pieces to `out`, refusing a file larger than MAX_DOWNLOAD_BYTES or
    one that takes longer than DOWNLOAD_SECONDS to arrive.
    """
    deadline = monotonic() + DOWNLOAD_SECONDS
    written = 0
    for piece in pieces:
        written += len(piece)
        if written > MAX_DOWNLOAD_BYTES:
            raise _UnavailableError(f"larger than {MAX_DOWNLOAD_BYTES // (1024 * 1024)} MB")
        if monotonic() > deadline:
            raise _UnavailableError(f"took longer than {DOWNLOAD_SECONDS // 60} minutes")
        out.write(piece)


def _address(host: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    """
    The address a host is written as, or None for a name. IPv4 is read as
    the system's resolver reads it, so that 2130706433, 0x7f000001 and 127.1
    are all 127.0.0.1, as they are when connected to.
    """
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    try:
        return ipaddress.IPv4Address(socket.inet_aton(host))
    except OSError:
        return None


def _check_hop(request: httpx.Request) -> None:
    """
    Refuse a request, the first or one a redirect leads to, that is not
    https or goes to this machine or its network by address. Origins
    redirect (the World Bank's do), so redirects are followed, but a
    publisher's server must not be able to send this machine elsewhere.
    """
    url = request.url
    if url.scheme != "https":
        raise _UnavailableError(f"refused to follow {url.scheme}://{url.host}: not https")
    host = url.host
    if host == "localhost" or host.endswith(".localhost"):
        raise _UnavailableError(f"refused to fetch from {host}")
    address = _address(host)
    if address is not None and not address.is_global:
        raise _UnavailableError(f"refused to fetch from {host}: not a public address")


def _fetch(source: _Source, client: httpx.Client, out: BinaryIO) -> None:
    if isinstance(source.location, Path):
        try:
            with source.location.open("rb") as file:
                _write_capped(iter(lambda: file.read(_CHUNK_BYTES), b""), out)
        except OSError as error:
            raise _UnavailableError(str(error)) from error
        return
    try:
        with client.stream("GET", source.location) as response:
            if response.status_code != httpx.codes.OK:
                raise _UnavailableError(f"HTTP {response.status_code}")
            _write_capped(response.iter_bytes(_CHUNK_BYTES), out)
    except httpx.HTTPError as error:
        raise _UnavailableError(f"{type(error).__name__}: {error}") from error


def _fetch_verified(
    source: _Source, document: ManifestDocument, client: httpx.Client, target: Path
) -> None:
    """Fetch into a file beside `target` and rename it into place if it checks out."""
    partial = target.with_name(f".{target.name}.part")
    try:
        with partial.open("wb") as out:
            _fetch(source, client, out)
        got = sha256_of(partial)
        if got != document.sha256:
            raise _MismatchError(
                f"the file from {source.name} has SHA-256 {got}, the manifest says "
                f"{document.sha256}. It was not saved"
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def _download_one(
    document: ManifestDocument, folder: Path, mirror: str | None, client: httpx.Client
) -> str:
    """What happened, as a line for the person running the step. Raises on failure."""
    target = folder / document.file_name
    if is_verified(target, document):
        return f"{document.id}: already downloaded"
    misses: list[str] = []
    for source in _sources(document, mirror):
        try:
            _fetch_verified(source, document, client, target)
        except _UnavailableError as error:
            misses.append(f"not from {source.name} ({error})")
            continue
        except _MismatchError as error:
            raise DownloadError(f"{document.id}: CHECKSUM MISMATCH: {error}") from error
        return f"{document.id}: downloaded from {source.name}"
    raise DownloadError(f"{document.id}: could not be downloaded: {'; '.join(misses)}")


def download(
    documents: Sequence[ManifestDocument],
    folder: Path,
    *,
    mirror: str | None = None,
    transport: httpx.BaseTransport | None = None,
) -> list[str]:
    """
    Fetch and verify every document, one line per document. Goes on past a
    failure so that one run reports them all, then raises `DownloadError`
    with every line, the failures included. `transport` is for the tests.
    """
    folder.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    failed = False
    with httpx.Client(
        transport=transport,
        follow_redirects=True,
        max_redirects=MAX_REDIRECTS,
        event_hooks={"request": [_check_hop]},
        timeout=TIMEOUT_SECONDS,
        headers={"User-Agent": USER_AGENT},
    ) as client:
        for document in documents:
            try:
                lines.append(_download_one(document, folder, mirror, client))
            except DownloadError as error:
                failed = True
                lines.append(str(error))
    if failed:
        raise DownloadError("\n".join(lines))
    return lines
