import warnings
from pathlib import Path

from PIL import Image, ImageOps

type ImageSize = tuple[int, int]

ALPHA_MODES = frozenset({"RGBA", "LA", "PA"})
EXIF_ORIENTATION_TAG = 0x0112
NORMAL_ORIENTATION = 1
TRANSPOSING_ORIENTATIONS = frozenset({5, 6, 7, 8})
WEBP_METHOD = 4


def has_transparency(image: Image.Image) -> bool:
    return image.mode in ALPHA_MODES or "transparency" in image.info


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
    with warnings.catch_warnings():
        # 只读尺寸不解码，图片再大也不用提醒
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            return oriented_size(image)


def try_image_size(path: Path) -> ImageSize | None:
    try:
        return image_size(path)
    except Exception:
        return None


def file_needs_exif_transpose(path: Path) -> bool:
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)
            with Image.open(path) as image:
                return needs_exif_transpose(image)
    except Exception:
        return False
