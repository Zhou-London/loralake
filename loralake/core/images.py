from PIL import Image

ALPHA_MODES = frozenset({"RGBA", "LA", "PA"})


def has_transparency(image: Image.Image) -> bool:
    return image.mode in ALPHA_MODES or "transparency" in image.info
