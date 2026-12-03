import json
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from PIL import Image

from ..core.dataset import Record
from ..core.files import write_text_atomically
from ..core.images import has_transparency
from ..core.jsonio import parse_json
from .curation import KeyPair

CACHE_FILE = ".dedup_cache.json"
CACHE_VERSION = 1
# 只决定哪些图交给人工确认，自动去除另有逐块比较把关，所以放宽一些。
# 中位数二值化的哈希恰好一半位为 1，距离总是偶数；实测 12～14 大多是真的差分，16 约三分之一，18 起基本是无关的图
DEFAULT_THRESHOLD = 16
MAX_THRESHOLD = 64
SAME_IMAGE_ASPECT_TOLERANCE = 0.02
SAME_IMAGE_MAX_BLOCK_DIFF = 10.0
COMPARED_SIZE = 128
BLOCK_SIZE = 8
HASH_INPUT_SIZE = 32
HASH_SIDE = 8
DEGRADED_TAGS = frozenset({"md5_mismatch", "downscaled", "resized", "jpeg_artifacts"})
MIN_IMAGES_WORTH_A_PROCESS_POOL = 16
MAX_POOL_WORKERS = 16
POOL_CHUNK_SIZE = 8
OPAQUE_WHITE = (255, 255, 255, 255)

type Pixels = npt.NDArray[np.float32]


class CachedFingerprint(TypedDict):
    sig: str
    phash: str
    aspect: float


class DedupCache(TypedDict):
    version: int
    images: dict[str, CachedFingerprint]
    pairs: dict[str, float]


def _dct_matrix(size: int, rows: int) -> npt.NDArray[np.float64]:
    k = np.arange(rows)[:, None]
    n = np.arange(size)[None, :]
    return np.cos(np.pi * (2 * n + 1) * k / (2 * size))


DCT = _dct_matrix(HASH_INPUT_SIZE, HASH_SIDE)


def _open_on_white(path: Path) -> Image.Image:
    with Image.open(path) as image:
        if has_transparency(image):
            rgba = image.convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", rgba.size, OPAQUE_WHITE), rgba).convert("RGB")
        return image.convert("RGB")


def _phash_and_aspect(path: Path) -> tuple[int, float]:
    image = _open_on_white(path)
    gray = np.asarray(image.convert("L").resize((HASH_INPUT_SIZE, HASH_INPUT_SIZE), Image.Resampling.LANCZOS),
                      dtype=np.float64)
    low_frequencies = (DCT @ gray @ DCT.T).flatten()
    bits = low_frequencies > np.median(low_frequencies[1:])
    return int(np.packbits(bits).view(">u8")[0]), image.width / image.height


def _downscaled_pixels(path: Path) -> Pixels:
    image = _open_on_white(path).resize((COMPARED_SIZE, COMPARED_SIZE), Image.Resampling.BOX)
    return np.asarray(image, dtype=np.float32)


def max_block_diff(a: Pixels, b: Pixels) -> float:
    blocks = COMPARED_SIZE // BLOCK_SIZE
    diff = np.abs(a - b).mean(axis=-1)
    return float(diff.reshape(blocks, BLOCK_SIZE, blocks, BLOCK_SIZE).mean(axis=(1, 3)).max())


def _file_signature(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}-{stat.st_mtime_ns}"


@dataclass(frozen=True)
class Candidate:
    a: str
    b: str
    is_same_image: bool


@dataclass(frozen=True)
class ReviewGroup:
    keys: list[str]
    pairs: list[KeyPair]
    settled: bool


@dataclass(frozen=True)
class DedupResult:
    records: list[Record]
    auto_dropped: frozenset[str]
    groups: list[ReviewGroup]

    @property
    def pending(self) -> list[ReviewGroup]:
        return [group for group in self.groups if not group.settled]


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, item: str) -> str:
        self.parent.setdefault(item, item)
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)

    def groups(self) -> list[list[str]]:
        groups: dict[str, list[str]] = {}
        for item in self.parent:
            groups.setdefault(self.find(item), []).append(item)
        return list(groups.values())


def _map_over_images[Result](function: Callable[[Path], Result], paths: list[Path]) -> list[Result]:
    if len(paths) < MIN_IMAGES_WORTH_A_PROCESS_POOL:
        return [function(path) for path in paths]
    workers = max(1, min(len(paths), os.cpu_count() or 1, MAX_POOL_WORKERS))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, paths, chunksize=POOL_CHUNK_SIZE))


def _load_cache(dataset_dir: Path) -> DedupCache:
    try:
        cache = parse_json((dataset_dir / CACHE_FILE).read_text(encoding="utf-8"), DedupCache)
        if cache.get("version") == CACHE_VERSION:
            return cache
    except (OSError, ValueError):
        pass
    return {"version": CACHE_VERSION, "images": {}, "pairs": {}}


def _fingerprints(paths: dict[str, Path], signatures: dict[str, str],
                  cached: dict[str, CachedFingerprint]) -> dict[str, CachedFingerprint]:
    fingerprints = {key: cached[key] for key in paths if key in cached and cached[key]["sig"] == signatures[key]}
    if stale := [key for key in paths if key not in fingerprints]:
        for key, (phash, aspect) in zip(stale, _map_over_images(_phash_and_aspect, [paths[key] for key in stale])):
            fingerprints[key] = {"sig": signatures[key], "phash": f"{phash:016x}", "aspect": aspect}
    return fingerprints


def _pairs_within_phash_distance(fingerprints: dict[str, CachedFingerprint], max_distance: int) -> list[KeyPair]:
    keys = sorted(fingerprints)
    hashes = np.array([int(fingerprints[key]["phash"], 16) for key in keys], dtype=np.uint64)
    near: list[KeyPair] = []
    for i in range(len(keys) - 1):
        distances = np.bitwise_count(hashes[i] ^ hashes[i + 1:])
        near += [(keys[i], keys[i + 1 + j]) for j in np.nonzero(distances <= max_distance)[0]]
    return near


def _block_diffs_of_same_aspect_pairs(near: list[KeyPair], paths: dict[str, Path], signatures: dict[str, str],
                                      fingerprints: dict[str, CachedFingerprint],
                                      cached: dict[str, float]) -> dict[str, float]:
    def pair_id(a: str, b: str) -> str:
        return _pair_id(a, b, signatures)

    def same_aspect(a: str, b: str) -> bool:
        ratio = fingerprints[a]["aspect"] / fingerprints[b]["aspect"]
        return bool(abs(np.log(ratio)) <= SAME_IMAGE_ASPECT_TOLERANCE)

    same_aspect_pairs = [(a, b) for a, b in near if same_aspect(a, b)]
    block_diffs = {pair_id(a, b): cached[pair_id(a, b)] for a, b in same_aspect_pairs if pair_id(a, b) in cached}
    if uncompared := [(a, b) for a, b in same_aspect_pairs if pair_id(a, b) not in block_diffs]:
        needed = sorted({key for pair in uncompared for key in pair})
        pixels = dict(zip(needed, _map_over_images(_downscaled_pixels, [paths[key] for key in needed])))
        for a, b in uncompared:
            block_diffs[pair_id(a, b)] = round(max_block_diff(pixels[a], pixels[b]), 2)
    return block_diffs


def _pair_id(a: str, b: str, signatures: dict[str, str]) -> str:
    return f"{a}:{signatures[a]}|{b}:{signatures[b]}"


def find_candidates(dataset_dir: Path, records: list[Record], max_phash_distance: int) -> list[Candidate]:
    cache = _load_cache(dataset_dir)
    paths = {record.key: dataset_dir / record.file for record in records}
    signatures = {key: _file_signature(path) for key, path in paths.items()}
    fingerprints = _fingerprints(paths, signatures, cache["images"])
    near = _pairs_within_phash_distance(fingerprints, max_phash_distance)
    block_diffs = _block_diffs_of_same_aspect_pairs(near, paths, signatures, fingerprints, cache["pairs"])

    updated_cache: DedupCache = {"version": CACHE_VERSION, "images": {**cache["images"], **fingerprints},
                                 "pairs": {**cache["pairs"], **block_diffs}}
    write_text_atomically(dataset_dir / CACHE_FILE, json.dumps(updated_cache, separators=(",", ":")))
    return [Candidate(a, b, block_diffs.get(_pair_id(a, b, signatures), np.inf) <= SAME_IMAGE_MAX_BLOCK_DIFF)
            for a, b in near]


def _preference_as_keeper(record: Record) -> tuple[int, bool, int]:
    return (-record.width * record.height, bool(record.all_tags & DEGRADED_TAGS), record.id)


def _keepers_of_same_images(candidates: list[Candidate], by_key: dict[str, Record]) -> dict[str, str]:
    same = _UnionFind()
    for candidate in candidates:
        if candidate.is_same_image:
            same.union(candidate.a, candidate.b)
    return {key: min(members, key=lambda member: _preference_as_keeper(by_key[member]))
            for members in same.groups() for key in members}


def _review_groups(candidates: list[Candidate], keeper_of: dict[str, str], by_key: dict[str, Record],
                   confirmed_pairs: set[KeyPair], dropped_keys: set[str]) -> list[ReviewGroup]:
    connected = _UnionFind()
    review_pairs: set[KeyPair] = set()
    for candidate in candidates:
        if candidate.is_same_image:
            continue
        a, b = sorted((keeper_of.get(candidate.a, candidate.a), keeper_of.get(candidate.b, candidate.b)))
        if a != b:
            connected.union(a, b)
            review_pairs.add((a, b))
    pairs_by_root: dict[str, list[KeyPair]] = {}
    for pair in sorted(review_pairs):
        pairs_by_root.setdefault(connected.find(pair[0]), []).append(pair)

    groups = []
    for pairs in pairs_by_root.values():
        keys = sorted({key for pair in pairs for key in pair}, key=lambda key: by_key[key].id)
        at_most_one_kept = sum(key not in dropped_keys for key in keys) <= 1
        all_confirmed = all(pair in confirmed_pairs for pair in pairs)
        groups.append(ReviewGroup(keys, pairs, settled=at_most_one_kept or all_confirmed))
    return sorted(groups, key=lambda group: by_key[group.keys[0]].id)


def deduplicate(dataset_dir: Path, records: list[Record], confirmed_pairs: set[KeyPair], dropped_keys: set[str],
                max_phash_distance: int) -> DedupResult:
    by_key = {record.key: record for record in records}
    candidates = find_candidates(dataset_dir, records, max_phash_distance)
    keeper_of = _keepers_of_same_images(candidates, by_key)
    auto_dropped = frozenset(key for key, keeper in keeper_of.items() if key != keeper)
    return DedupResult(
        records=[record for record in records if record.key not in auto_dropped],
        auto_dropped=auto_dropped,
        groups=_review_groups(candidates, keeper_of, by_key, confirmed_pairs, dropped_keys),
    )
