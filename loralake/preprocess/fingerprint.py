import json
import os
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt
from PIL import Image

from ..core.files import write_text_atomically
from ..core.images import has_transparency, open_image, with_exif_transposed
from ..core.jsonio import parse_json

CACHE_FILE = ".dedup_cache.json"
CACHE_VERSION = 2
HASH_INPUT_SIZE = 64
HASH_SIDE = 16
HASH_BITS = HASH_SIDE * HASH_SIDE
COMPARED_SIZE = 128
BLOCK_SIZE = 8
MIN_IMAGES_WORTH_A_PROCESS_POOL = 16
MAX_POOL_WORKERS = 16
POOL_CHUNK_SIZE = 8
OPAQUE_WHITE = (255, 255, 255, 255)

type Pixels = npt.NDArray[np.float32]
type HashWords = npt.NDArray[np.uint64]
type KeyPair = tuple[str, str]


class Fingerprint(TypedDict):
    sig: str
    phash: str
    aspect: float


class FingerprintCache(TypedDict):
    version: int
    images: dict[str, Fingerprint]
    pairs: dict[str, float]


def _dct_matrix(size: int, rows: int) -> npt.NDArray[np.float64]:
    k = np.arange(rows)[:, None]
    n = np.arange(size)[None, :]
    return np.cos(np.pi * (2 * n + 1) * k / (2 * size))


DCT = _dct_matrix(HASH_INPUT_SIZE, HASH_SIDE)


def open_on_white(path: Path) -> Image.Image:
    with open_image(path) as raw:
        image = with_exif_transposed(raw)
        if has_transparency(image):
            rgba = image.convert("RGBA")
            return Image.alpha_composite(Image.new("RGBA", rgba.size, OPAQUE_WHITE), rgba).convert("RGB")
        return image.convert("RGB")


def _phash_and_aspect(path: Path) -> tuple[str, float]:
    image = open_on_white(path)
    gray = np.asarray(image.convert("L").resize((HASH_INPUT_SIZE, HASH_INPUT_SIZE), Image.Resampling.LANCZOS),
                      dtype=np.float64)
    low_frequencies = (DCT @ gray @ DCT.T).flatten()
    without_average_brightness = low_frequencies[1:]
    bits = low_frequencies > np.median(without_average_brightness)
    return np.packbits(bits).tobytes().hex(), image.width / image.height


def hash_words(phash: str) -> HashWords:
    return np.frombuffer(bytes.fromhex(phash), dtype=">u8").astype(np.uint64)


def _downscaled_pixels(path: Path) -> Pixels:
    image = open_on_white(path).resize((COMPARED_SIZE, COMPARED_SIZE), Image.Resampling.BOX)
    return np.asarray(image, dtype=np.float32)


def max_block_diff(a: Pixels, b: Pixels) -> float:
    blocks = COMPARED_SIZE // BLOCK_SIZE
    diff = np.abs(a - b).mean(axis=-1)
    return float(diff.reshape(blocks, BLOCK_SIZE, blocks, BLOCK_SIZE).mean(axis=(1, 3)).max())


def file_signature(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}-{stat.st_mtime_ns}"


def _map_over_images[Result](function: Callable[[Path], Result], paths: list[Path]) -> list[Result]:
    if len(paths) < MIN_IMAGES_WORTH_A_PROCESS_POOL:
        return [function(path) for path in paths]
    workers = max(1, min(len(paths), os.cpu_count() or 1, MAX_POOL_WORKERS))
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(function, paths, chunksize=POOL_CHUNK_SIZE))


class Fingerprints:
    def __init__(self, dataset_dir: Path, paths: dict[str, Path]) -> None:
        self.dataset_dir = dataset_dir
        self.paths = paths
        self.signatures = {key: file_signature(path) for key, path in paths.items()}
        self._cache = self._load_cache()
        self.of_image = self._fingerprints()
        self._block_diffs: dict[str, float] = {}

    def _load_cache(self) -> FingerprintCache:
        try:
            cache = parse_json((self.dataset_dir / CACHE_FILE).read_text(encoding="utf-8"), FingerprintCache)
            if cache.get("version") == CACHE_VERSION:
                return cache
        except (OSError, ValueError):
            pass
        return {"version": CACHE_VERSION, "images": {}, "pairs": {}}

    def _fingerprints(self) -> dict[str, Fingerprint]:
        cached = self._cache["images"]
        fingerprints = {key: cached[key] for key in self.paths
                        if key in cached and cached[key]["sig"] == self.signatures[key]}
        if stale := [key for key in self.paths if key not in fingerprints]:
            computed = _map_over_images(_phash_and_aspect, [self.paths[key] for key in stale])
            for key, (phash, aspect) in zip(stale, computed):
                fingerprints[key] = {"sig": self.signatures[key], "phash": phash, "aspect": aspect}
        return fingerprints

    def _pair_id(self, a: str, b: str) -> str:
        return f"{a}:{self.signatures[a]}|{b}:{self.signatures[b]}"

    def aspect_ratio(self, key: str) -> float:
        return self.of_image[key]["aspect"]

    def compare_pixels(self, pairs: list[tuple[str, str]]) -> None:
        cached = self._cache["pairs"]
        self._block_diffs |= {pair_id: cached[pair_id] for a, b in pairs if (pair_id := self._pair_id(a, b)) in cached}
        if uncompared := [(a, b) for a, b in pairs if self._pair_id(a, b) not in self._block_diffs]:
            needed = sorted({key for pair in uncompared for key in pair})
            pixels = dict(zip(needed, _map_over_images(_downscaled_pixels, [self.paths[key] for key in needed])))
            for a, b in uncompared:
                self._block_diffs[self._pair_id(a, b)] = round(max_block_diff(pixels[a], pixels[b]), 2)

    def block_diff(self, a: str, b: str) -> float | None:
        return self._block_diffs.get(self._pair_id(a, b))

    def save(self) -> None:
        updated: FingerprintCache = {"version": CACHE_VERSION, "images": {**self._cache["images"], **self.of_image},
                                     "pairs": {**self._cache["pairs"], **self._block_diffs}}
        write_text_atomically(self.dataset_dir / CACHE_FILE, json.dumps(updated, separators=(",", ":")))
