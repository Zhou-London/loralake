from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFilter
from scipy import ndimage

from ...core.dataset import CropBox
from ...core.net import RemoteFile
from .onnx_runtime import FloatArray, OnnxSession

LAMA_MANGA_COMMIT = "b55497aadbfcb9740e1ed16f008268d71b4f3f79"
LAMA_MANGA_FILE = "lama-manga.onnx"
LAMA_MANGA_MODEL = RemoteFile(
    f"https://huggingface.co/mayocream/lama-manga-onnx/resolve/{LAMA_MANGA_COMMIT}/{LAMA_MANGA_FILE}",
    sha256="4512adab295ee5a5e02ccd1bdf8d45dccbac88309d9cff1532ffd5de876f02a4",
)

LAMA_TILE_SIDE = 512
CLUSTER_MERGE_KERNEL = 65
CONTEXT_SCALE_FACTOR = 2.5
BLEND_FEATHER_RADIUS = 2.0
NORMALIZED_OUTPUT_CEILING = 2.0

type MaskArray = npt.NDArray[np.uint8]


def lama_model_path(cache_dir: Path) -> Path:
    return cache_dir / "lama_manga" / LAMA_MANGA_FILE


def _tile_input_side(session: OnnxSession) -> int:
    shape = session.inputs[0].shape
    if len(shape) >= 4 and isinstance(shape[2], int) and shape[2] > 0:
        return shape[2]
    return LAMA_TILE_SIDE


def _run_lama_tile(session: OnnxSession, tile_rgb: Image.Image, tile_mask: Image.Image) -> Image.Image:
    orig_size = tile_rgb.size
    side = _tile_input_side(session)
    work_rgb = tile_rgb.resize((side, side), Image.Resampling.BILINEAR) if orig_size != (side, side) else tile_rgb
    work_mask = tile_mask.resize((side, side), Image.Resampling.NEAREST) if orig_size != (side, side) else tile_mask

    img_hwc = np.asarray(work_rgb, dtype=np.float32) / 255.0
    mask_hw = (np.asarray(work_mask, dtype=np.float32) >= 128.0).astype(np.float32)
    img_nchw = np.ascontiguousarray(np.transpose(img_hwc, (2, 0, 1))[np.newaxis, :, :, :], dtype=np.float32)
    mask_nchw = np.ascontiguousarray(mask_hw[np.newaxis, np.newaxis, :, :], dtype=np.float32)
    masked_img = np.ascontiguousarray(img_nchw * (1.0 - mask_nchw), dtype=np.float32)

    feeds: dict[str, FloatArray]
    if len(session.inputs) >= 2:
        first_meta, second_meta = session.inputs[0], session.inputs[1]
        first_ch = first_meta.shape[1] if len(first_meta.shape) >= 2 else None
        if first_ch == 1 or "mask" in first_meta.name.lower():
            feeds = {first_meta.name: mask_nchw, second_meta.name: masked_img}
        else:
            feeds = {first_meta.name: masked_img, second_meta.name: mask_nchw}
    else:
        combined = np.ascontiguousarray(np.concatenate([masked_img, mask_nchw], axis=1), dtype=np.float32)
        feeds = {session.inputs[0].name: combined}

    outputs = session.run(feeds)
    if not outputs:
        return tile_rgb
    raw = outputs[0]
    rgb_chw = raw[0] if raw.ndim == 4 else raw
    rgb_hwc = np.transpose(rgb_chw, (1, 2, 0)) if rgb_chw.shape[0] == 3 else rgb_chw
    scale = 255.0 if float(rgb_hwc.max()) <= NORMALIZED_OUTPUT_CEILING else 1.0
    reconstructed = np.clip(np.rint(rgb_hwc * scale), 0.0, 255.0).astype(np.uint8)
    result = Image.fromarray(reconstructed, mode="RGB")
    if orig_size != (side, side):
        result = result.resize(orig_size, Image.Resampling.LANCZOS)
    return result


def _context_window_for(box: CropBox, width: int, height: int) -> CropBox:
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    side = min(max(width, height), max(LAMA_TILE_SIDE, round(max(bw, bh) * CONTEXT_SCALE_FACTOR)))
    win_w = min(width, side)
    win_h = min(height, side)
    cx = (x1 + x2) // 2
    cy = (y1 + y2) // 2
    wx1 = max(0, min(width - win_w, cx - win_w // 2))
    wy1 = max(0, min(height - win_h, cy - win_h // 2))
    return (wx1, wy1, wx1 + win_w, wy1 + win_h)


def _cluster_mask_boxes(binary_mask: MaskArray) -> list[CropBox]:
    merged: MaskArray = np.asarray(ndimage.maximum_filter(binary_mask, size=CLUSTER_MERGE_KERNEL), dtype=np.uint8)
    labeled, count = ndimage.label(merged > 0)
    if count == 0:
        return []
    boxes: list[CropBox] = []
    for obj_slice in ndimage.find_objects(labeled):
        if obj_slice is None:
            continue
        ys, xs = obj_slice
        sub_mask = binary_mask[ys, xs]
        nz_y, nz_x = np.nonzero(sub_mask > 0)
        if nz_y.size == 0:
            continue
        x1 = int(xs.start) + int(nz_x.min())
        y1 = int(ys.start) + int(nz_y.min())
        x2 = int(xs.start) + int(nz_x.max()) + 1
        y2 = int(ys.start) + int(nz_y.max()) + 1
        boxes.append((x1, y1, x2, y2))
    return boxes


def inpaint_masked_regions(session: OnnxSession, image: Image.Image, binary_mask: MaskArray) -> Image.Image:
    rgb = image.convert("RGB")
    if not bool(binary_mask.any()):
        return rgb
    clusters = _cluster_mask_boxes(binary_mask)
    if not clusters:
        return rgb

    width, height = rgb.size
    canvas = rgb.copy()
    mask_pil = Image.fromarray(binary_mask, mode="L")
    for cluster_box in clusters:
        wx1, wy1, wx2, wy2 = _context_window_for(cluster_box, width, height)
        tile_rgb = canvas.crop((wx1, wy1, wx2, wy2))
        tile_mask = mask_pil.crop((wx1, wy1, wx2, wy2))
        inpainted = _run_lama_tile(session, tile_rgb, tile_mask)
        feathered = tile_mask.filter(ImageFilter.GaussianBlur(BLEND_FEATHER_RADIUS))
        blended = Image.composite(inpainted, tile_rgb, feathered)
        canvas.paste(blended, (wx1, wy1))
    return canvas
