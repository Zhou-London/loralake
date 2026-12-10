import warnings
from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

type ImageSize = tuple[int, int]

ALPHA_MODES = frozenset({"RGBA", "LA", "PA"})
EXIF_ORIENTATION_TAG = 0x0112
NORMAL_ORIENTATION = 1
TRANSPOSING_ORIENTATIONS = frozenset({5, 6, 7, 8})
WEBP_METHOD = 4
OPAQUE_ALPHA_FLOOR = 250
MIN_TRANSPARENT_PIXEL_SHARE = 0.05
WHITE_BORDER_THUMB_SIDE = 128
WHITE_BORDER_BAND_FRACTION = 0.04
NEAR_WHITE_MIN_CHANNEL = 240
NEAR_WHITE_MAX_SPREAD = 15
WHITE_BORDER_MIN_SHARE = 0.45
HEADER_PROBE_BYTES = 32
JPEG_SIGNATURE = b"\xff\xd8\xff"
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"
PNG_IHDR_CHUNK = b"IHDR"
PNG_ALPHA_COLOR_TYPES = frozenset({4, 6})
WEBP_RIFF_SIGNATURE = b"RIFF"
WEBP_FORMAT_SIGNATURE = b"WEBP"
WEBP_LOSSY_VP8_CHUNK = b"VP8 "
WEBP_EXTENDED_CHUNK = b"VP8X"
WEBP_ALPHA_FLAG = 0x10


@contextmanager
def _open_image_ignoring_decompression_bomb(path: Path) -> Iterator[Image.Image]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            yield image


def _alpha_extrema_has_transparency(image: Image.Image) -> bool:
    alpha_image = image if image.mode in ("RGBA", "LA") else image.convert("RGBA")
    extrema = alpha_image.getchannel("A").getextrema()
    return isinstance(extrema[0], (int, float)) and extrema[0] < 255


def has_transparency(image: Image.Image) -> bool:
    if image.mode not in ALPHA_MODES and "transparency" not in image.info:
        return False
    return _alpha_extrema_has_transparency(image)


def exif_orientation(image: Image.Image) -> int:
    try:
        value = image.getexif().get(EXIF_ORIENTATION_TAG, NORMAL_ORIENTATION)
        return value if isinstance(value, int) else NORMAL_ORIENTATION
    except Exception:
        return NORMAL_ORIENTATION


def needs_exif_transpose(image: Image.Image) -> bool:
    return exif_orientation(image) not in (0, NORMAL_ORIENTATION)


def oriented_size(image: Image.Image) -> ImageSize:
    width, height = image.size
    return (height, width) if exif_orientation(image) in TRANSPOSING_ORIENTATIONS else (width, height)


def with_exif_transposed(image: Image.Image) -> Image.Image:
    return ImageOps.exif_transpose(image) if needs_exif_transpose(image) else image


def to_rgb_or_rgba(image: Image.Image, *, allow_alpha: bool = True) -> Image.Image:
    upright = with_exif_transposed(image)
    return upright.convert("RGBA" if allow_alpha and has_transparency(upright) else "RGB")


def image_size(path: Path) -> ImageSize:
    with _open_image_ignoring_decompression_bomb(path) as image:
        return oriented_size(image)


def try_image_size(path: Path) -> ImageSize | None:
    try:
        return image_size(path)
    except Exception:
        return None


def file_needs_exif_transpose(path: Path) -> bool:
    try:
        with _open_image_ignoring_decompression_bomb(path) as image:
            return needs_exif_transpose(image)
    except Exception:
        return False


def _may_have_alpha_stream(path: Path) -> bool:
    header = path.read_bytes()[:HEADER_PROBE_BYTES]
    if header.startswith(JPEG_SIGNATURE):
        return False
    if len(header) >= 21 and header[:4] == WEBP_RIFF_SIGNATURE and header[8:12] == WEBP_FORMAT_SIGNATURE:
        chunk = header[12:16]
        if chunk == WEBP_LOSSY_VP8_CHUNK:
            return False
        if chunk == WEBP_EXTENDED_CHUNK:
            return bool(header[20] & WEBP_ALPHA_FLAG)
        return True
    if len(header) >= 26 and header.startswith(PNG_SIGNATURE) and header[12:16] == PNG_IHDR_CHUNK:
        if header[25] in PNG_ALPHA_COLOR_TYPES:
            return True
    return True


@lru_cache(maxsize=8192)
def _cached_transparent_background(resolved_path: str, size: int, mtime_ns: int) -> bool:
    del size, mtime_ns
    path = Path(resolved_path)
    if not _may_have_alpha_stream(path):
        return False
    with _open_image_ignoring_decompression_bomb(path) as image:
        if image.mode not in ALPHA_MODES and "transparency" not in image.info:
            return False
        width, height = image.size
        total_pixels = width * height
        if total_pixels <= 0:
            return False
        alpha_histogram = image.convert("RGBA").getchannel("A").histogram()
        transparent_pixels = sum(alpha_histogram[:OPAQUE_ALPHA_FLOOR])
        return transparent_pixels >= total_pixels * MIN_TRANSPARENT_PIXEL_SHARE


def file_has_transparent_background(path: Path) -> bool:
    try:
        stat = path.stat()
        return _cached_transparent_background(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except Exception:
        return False


def near_white_pixel_mask(rgb: np.ndarray[tuple[int, int, int], np.dtype[np.uint8]]) -> np.ndarray[tuple[int, int], np.dtype[np.bool_]]:
    channel_min = rgb.min(axis=-1)
    channel_max = rgb.max(axis=-1)
    return (channel_min >= NEAR_WHITE_MIN_CHANNEL) & ((channel_max - channel_min) <= NEAR_WHITE_MAX_SPREAD)


@lru_cache(maxsize=8192)
def _cached_white_border(resolved_path: str, size: int, mtime_ns: int) -> bool:
    del size, mtime_ns
    with _open_image_ignoring_decompression_bomb(Path(resolved_path)) as image:
        rgb_image = to_rgb_or_rgba(image, allow_alpha=False)
        rgb_image.thumbnail((WHITE_BORDER_THUMB_SIDE, WHITE_BORDER_THUMB_SIDE), Image.Resampling.BILINEAR)
        rgb = np.asarray(rgb_image, dtype=np.uint8)
    height, width = rgb.shape[:2]
    if height <= 0 or width <= 0:
        return False
    band = max(1, int(min(height, width) * WHITE_BORDER_BAND_FRACTION))
    is_white = near_white_pixel_mask(rgb)
    border_mask = np.zeros((height, width), dtype=np.bool_)
    border_mask[:band, :] = True
    border_mask[-band:, :] = True
    border_mask[:, :band] = True
    border_mask[:, -band:] = True
    border_pixels = int(border_mask.sum())
    return bool(border_pixels > 0 and float(is_white[border_mask].sum()) / border_pixels >= WHITE_BORDER_MIN_SHARE)


def file_has_white_border(path: Path) -> bool:
    try:
        stat = path.stat()
        return _cached_white_border(str(path.resolve()), stat.st_size, stat.st_mtime_ns)
    except Exception:
        return False
