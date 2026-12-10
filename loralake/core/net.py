import asyncio
import hashlib
import os
import random
import re
import time
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

import httpx

from .. import __version__
from .config import Config
from .errors import LoralakeError

USER_AGENT = f"loralake/{__version__}"
RETRY_STATUS = frozenset({500, 502, 503, 504, 520, 521, 522, 524})
TOO_MANY_REQUESTS = 429
RATE_LIMIT_PAUSE = 60.0
MAX_RATE_LIMIT_RETRIES = 30
MAX_RETRIES = 5
MAX_BACKOFF = 60.0
REQUEST_TIMEOUT = 30.0
CONNECT_TIMEOUT = 15.0
MAX_CONNECTIONS = 64
MAX_KEEPALIVE_CONNECTIONS = 32
DOWNLOAD_CHUNK_SIZE = 1 << 20
DOWNLOAD_TIMEOUT = 60.0
UNFINISHED_DOWNLOAD_SUFFIX = ".part"

type QueryParams = Mapping[str, str | int]
type Progress = Callable[[int, int], None]


class RequestError(LoralakeError):
    pass


@dataclass(frozen=True)
class RemoteFile:
    url: str
    sha256: str


def backoff_delay(attempt: int, cap: float = MAX_BACKOFF) -> float:
    return min(cap, 2.0**attempt) + random.random()


class SiteGate:
    def __init__(self) -> None:
        self.paused_until = 0.0
        self.times_paused = 0

    def remaining_pause(self) -> float:
        return max(0.0, self.paused_until - time.monotonic())

    async def wait(self) -> None:
        while (remaining := self.remaining_pause()) > 0:
            await asyncio.sleep(remaining)

    def pause(self, response: httpx.Response | None = None) -> None:
        seconds = max(RATE_LIMIT_PAUSE, _server_requested_pause(response))
        now = time.monotonic()
        if now >= self.paused_until:
            self.times_paused += 1
            self.paused_until = now + seconds


def _server_requested_pause(response: httpx.Response | None) -> float:
    if response is None:
        return 0.0
    retry_after = response.headers.get("Retry-After", "")
    if retry_after.isdigit():
        return float(retry_after)
    reset = re.search(r";t=(\d+)", response.headers.get("RateLimit", ""))
    return float(reset.group(1)) + 1 if reset else 0.0


_GATES: dict[str, SiteGate] = {}


def _site_of(url: str) -> str:
    return ".".join((urlsplit(url).hostname or "").split(".")[-2:])


def gate_for(url: str) -> SiteGate:
    return _GATES.setdefault(_site_of(url), SiteGate())


def paused_sites() -> list[tuple[str, float]]:
    return [(site, gate.remaining_pause()) for site, gate in _GATES.items() if gate.remaining_pause() > 0]


def total_pauses() -> int:
    return sum(gate.times_paused for gate in _GATES.values())


def make_client(config: Config) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={"User-Agent": USER_AGENT},
        timeout=httpx.Timeout(REQUEST_TIMEOUT, connect=CONNECT_TIMEOUT),
        follow_redirects=True,
        proxy=config.proxy or None,
        limits=httpx.Limits(max_connections=MAX_CONNECTIONS, max_keepalive_connections=MAX_KEEPALIVE_CONNECTIONS),
    )


async def request(client: httpx.AsyncClient, method: str, url: str, *, params: QueryParams | None = None,
                  headers: Mapping[str, str] | None = None, follow_redirects: bool = True,
                  retries: int = MAX_RETRIES) -> httpx.Response:
    gate = gate_for(url)
    last_error: Exception | None = None
    attempt = rate_limited = 0
    while attempt <= retries:
        await gate.wait()
        try:
            response = await client.request(method, url, params=params, headers=headers,
                                            follow_redirects=follow_redirects)
        except httpx.TransportError as e:
            last_error = e
            attempt += 1
            await asyncio.sleep(backoff_delay(attempt))
            continue
        if response.status_code == TOO_MANY_REQUESTS and rate_limited < MAX_RATE_LIMIT_RETRIES:
            rate_limited += 1
            gate.pause(response)
            continue
        if response.status_code in RETRY_STATUS and attempt < retries:
            attempt += 1
            await asyncio.sleep(backoff_delay(attempt))
            continue
        return response
    raise RequestError(f"{method} {url} failed: {last_error!r}")


def _chunks_of(file: Path) -> Iterator[bytes]:
    if file.exists():
        with file.open("rb") as content:
            while chunk := content.read(DOWNLOAD_CHUNK_SIZE):
                yield chunk


async def download_verified(client: httpx.AsyncClient, remote: RemoteFile, target: Path,
                            on_progress: Progress) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    unfinished = target.with_name(f"{target.name}{UNFINISHED_DOWNLOAD_SUFFIX}")
    digest = hashlib.sha256()
    already_downloaded = 0
    for chunk in _chunks_of(unfinished):
        digest.update(chunk)
        already_downloaded += len(chunk)
    the_rest = {"Range": f"bytes={already_downloaded}-"} if already_downloaded else {}
    try:
        async with client.stream("GET", remote.url, headers=the_rest, timeout=DOWNLOAD_TIMEOUT) as response:
            if response.status_code != httpx.codes.REQUESTED_RANGE_NOT_SATISFIABLE:
                response.raise_for_status()
                if response.status_code != httpx.codes.PARTIAL_CONTENT:
                    digest, already_downloaded = hashlib.sha256(), 0
                total = already_downloaded + int(response.headers.get("Content-Length") or 0)
                with unfinished.open("ab" if already_downloaded else "wb") as file:
                    async for chunk in response.aiter_bytes(DOWNLOAD_CHUNK_SIZE):
                        file.write(chunk)
                        digest.update(chunk)
                        on_progress(file.tell(), total)
        if digest.hexdigest() != remote.sha256:
            unfinished.unlink()
            raise RequestError(f"checksum mismatch for {target.name} (discarded)", hint="re-run to download again")
        os.replace(unfinished, target)
    except (httpx.HTTPError, OSError) as e:
        raise RequestError(f"failed to download {target.name}: {e!r}",
                           hint=f"re-run to resume, or place {remote.url} at {target}") from e
