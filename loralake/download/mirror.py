import asyncio
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Self

import httpx
import numpy as np
import numpy.typing as npt

from ..core.errors import LoralakeError
from ..core.files import replaced_atomically
from ..core.net import request
from .booru import Post

REPO = "nyanko-devs/danbooru2026"
INDEX_REPO = "petersunde/danbooru2026-index"
INDEX_FILE = "tar-index.parquet"
INDEX_COLUMNS = ("id", "offset_bytes", "length_bytes")
SHARD_COUNT = 1000
SIGNED_URL_TTL = 50 * 60
REDIRECT_STATUS = frozenset({301, 302, 303, 307, 308})
ACCESS_DENIED_STATUS = frozenset({httpx.codes.UNAUTHORIZED, httpx.codes.FORBIDDEN})


class MirrorError(LoralakeError):
    pass


class TarEntry(NamedTuple):
    offset: int
    size: int


class SignedUrl(NamedTuple):
    url: str
    signed_at: float


def _resolve_url(repo: str, path: str) -> str:
    return f"https://huggingface.co/datasets/{repo}/resolve/main/{path}"


def _column_file(index_dir: Path, column: str) -> Path:
    return index_dir / f"{column}.npy"


def convert_index(parquet: Path, index_dir: Path) -> None:
    import polars as pl

    table = pl.read_parquet(parquet, columns=list(INDEX_COLUMNS)).sort("id")
    for column in INDEX_COLUMNS:
        with replaced_atomically(_column_file(index_dir, column)) as partial, partial.open("wb") as f:
            np.save(f, table[column].to_numpy().astype(np.int64))


@dataclass(frozen=True)
class TarIndex:
    ids: npt.NDArray[np.int64]
    offsets: npt.NDArray[np.int64]
    lengths: npt.NDArray[np.int64]

    @classmethod
    def load(cls, index_dir: Path) -> Self:
        ids, offsets, lengths = (np.load(_column_file(index_dir, column), mmap_mode="r") for column in INDEX_COLUMNS)
        return cls(ids, offsets, lengths)

    @staticmethod
    def is_cached(index_dir: Path) -> bool:
        return all(_column_file(index_dir, column).exists() for column in INDEX_COLUMNS)

    @property
    def max_id(self) -> int:
        return int(self.ids[-1])

    def find(self, post_id: int) -> TarEntry | None:
        position = int(np.searchsorted(self.ids, post_id))
        if position >= len(self.ids) or self.ids[position] != post_id:
            return None
        return TarEntry(int(self.offsets[position]), int(self.lengths[position]))


class Mirror:
    def __init__(self, client: httpx.AsyncClient, token: str, index: TarIndex) -> None:
        self.client = client
        self.token = token
        self.index = index
        self._signed_urls: dict[int, SignedUrl] = {}
        self._shard_locks: defaultdict[int, asyncio.Lock] = defaultdict(asyncio.Lock)

    @classmethod
    async def open(cls, client: httpx.AsyncClient, token: str, cache_dir: Path) -> Self:
        headers = _auth_headers(token)
        await _verify_access(client, headers)
        index_dir = cache_dir / REPO.replace("/", "__")
        if not TarIndex.is_cached(index_dir):
            await _download_index(client, headers, index_dir)
        return cls(client, token, TarIndex.load(index_dir))

    @property
    def max_id(self) -> int:
        return self.index.max_id

    @staticmethod
    def shard_of(post: Post) -> int:
        return post.id % SHARD_COUNT

    def find(self, post: Post) -> TarEntry | None:
        return self.index.find(post.id)

    async def signed_shard_url(self, shard: int, refresh: bool = False) -> str:
        async with self._shard_locks[shard]:
            cached = self._signed_urls.get(shard)
            if cached and not refresh and time.monotonic() - cached.signed_at < SIGNED_URL_TTL:
                return cached.url
            response = await request(
                self.client, "GET", _resolve_url(REPO, f"original/data-{shard:04d}.tar"),
                headers={**_auth_headers(self.token), "Range": "bytes=0-0"}, follow_redirects=False,
            )
            location = response.headers.get("location")
            if response.status_code not in REDIRECT_STATUS or not location:
                raise MirrorError(f"failed to resolve mirror shard {shard:04d}: HTTP {response.status_code}")
            self._signed_urls[shard] = SignedUrl(str(location), time.monotonic())
            return str(location)


def _auth_headers(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def _verify_access(client: httpx.AsyncClient, headers: dict[str, str]) -> None:
    response = await request(client, "HEAD", _resolve_url(REPO, "README.md"), headers=headers)
    if response.status_code in ACCESS_DENIED_STATUS:
        raise MirrorError(f"access denied for {REPO} (HTTP {response.status_code}); check HF_API_KEY and dataset terms")
    if response.status_code >= httpx.codes.BAD_REQUEST:
        raise MirrorError(f"cannot access {REPO} (HTTP {response.status_code})")


async def _download_index(client: httpx.AsyncClient, headers: dict[str, str], index_dir: Path) -> None:
    response = await request(client, "GET", _resolve_url(INDEX_REPO, INDEX_FILE), headers=headers)
    if response.status_code != httpx.codes.OK:
        raise MirrorError(f"failed to download mirror index: HTTP {response.status_code}")
    index_dir.mkdir(parents=True, exist_ok=True)
    parquet = index_dir / INDEX_FILE
    parquet.write_bytes(response.content)
    await asyncio.to_thread(convert_index, parquet, index_dir)
    parquet.unlink()
