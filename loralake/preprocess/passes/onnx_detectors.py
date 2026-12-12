from dataclasses import dataclass
from pathlib import Path

import numpy as np
import numpy.typing as npt
from PIL import Image
from scipy import ndimage

from ...core.dataset import CropBox
from ...core.net import RemoteFile
from .onnx_runtime import FloatArray, OnnxSession

ANIME_HEAD_COMMIT = "06604feee81983792a57c21081e539c0ae229833"
ANIME_HEAD_FILE = "head_detect_v1.6_s.onnx"
ANIME_HEAD_MODEL = RemoteFile(
    f"https://huggingface.co/deepghs/anime_head_detection/resolve/{ANIME_HEAD_COMMIT}/head_detect_v1.6_s/model.onnx",
    sha256="8fe0b41218bd70ded5c784f3340bdfd3fd0b23f6dafe9a0faf45623b25da7565",
)
ANIME_HEAD_DEFAULT_THRESHOLD = 0.381

ANIME_PERSON_COMMIT = "e39c744c22432ad01f91dd254fe2b02c8d878b8c"
ANIME_PERSON_FILE = "person_detect_v1.3_s.onnx"
ANIME_PERSON_MODEL = RemoteFile(
    f"https://huggingface.co/deepghs/anime_person_detection/resolve/{ANIME_PERSON_COMMIT}/person_detect_v1.3_s/model.onnx",
    sha256="6da88929438cd442e31e45ff4f934dd2d7eb9cf7a423c22885d650ee52550f90",
)
ANIME_PERSON_DEFAULT_THRESHOLD = 0.324

OCR_DET_COMMIT = "e7bd63d9c674c96bd4fdab435af0efb383919c18"
OCR_DET_FILE = "ch_PP-OCRv4_server_det.onnx"
OCR_DET_MODEL = RemoteFile(
    f"https://huggingface.co/deepghs/paddleocr/resolve/{OCR_DET_COMMIT}/det/ch_PP-OCRv4_server_det/model.onnx",
    sha256="fbff8d15a21e7321837c4de9182496db06b7c9acc0ca471df4b50f4550165d95",
)

WATERMARK_YOLO_COMMIT = "7ff5f79c5d6c2b72b5be446eff47c7e2c4eede13"
WATERMARK_YOLO_FILE = "watermark_yolo11.onnx"
WATERMARK_YOLO_MODEL = RemoteFile(
    f"https://huggingface.co/ayan4m1/Watermark-Detection-YOLO11-ONNX/resolve/{WATERMARK_YOLO_COMMIT}/onnx/model.onnx",
    sha256="f3638870eedb2ac4ea202d25da35ac2ae520ba33d572479d1d9cfc671aaa253e",
)
WATERMARK_YOLO_THRESHOLD = 0.35

YOLO_INPUT_SIDE = 640
YOLO_PAD_VALUE = 114
YOLO_DEFAULT_IOU_THRESHOLD = 0.45

# PaddleOCR DBNet expects BGR channel order normalized positionally by RGB ImageNet mean/std.
OCR_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
OCR_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)
OCR_STRIDE = 32
OCR_PROB_THRESHOLD = 0.30
OCR_CORNER_WIDTH_FRACTION = 0.38
OCR_CORNER_HEIGHT_FRACTION = 0.26
OCR_CORNER_MAX_SIDE = 960
OCR_STRIP_HEIGHT_FRACTION = 0.14
OCR_STRIP_MAX_WIDTH = 1280

EDGE_MARGIN_X_FRACTION = 0.24
EDGE_MARGIN_Y_FRACTION = 0.20
MAX_ARTIFACT_AREA_FRACTION = 0.08
MIN_TEXT_COMPONENT_PIXELS = 12
TEXT_UNCLIP_MIN_PX = 6
TEXT_UNCLIP_MAX_PX = 20
TEXT_UNCLIP_HEIGHT_RATIO = 0.25

type MaskArray = npt.NDArray[np.uint8]


@dataclass(frozen=True)
class DetectionBox:
    x1: int
    y1: int
    x2: int
    y2: int
    score: float

    @property
    def width(self) -> int:
        return max(0, self.x2 - self.x1)

    @property
    def height(self) -> int:
        return max(0, self.y2 - self.y1)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center_x(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def center_y(self) -> float:
        return (self.y1 + self.y2) / 2.0

    @property
    def as_crop_box(self) -> CropBox:
        return (self.x1, self.y1, self.x2, self.y2)


def box_iou(a: DetectionBox | CropBox, b: DetectionBox | CropBox) -> float:
    ax1, ay1, ax2, ay2 = a.as_crop_box if isinstance(a, DetectionBox) else a
    bx1, by1, bx2, by2 = b.as_crop_box if isinstance(b, DetectionBox) else b
    inter_w = max(0, min(ax2, bx2) - max(ax1, bx1))
    inter_h = max(0, min(ay2, by2) - max(ay1, by1))
    inter = inter_w * inter_h
    if inter <= 0:
        return 0.0
    union = max(0, ax2 - ax1) * max(0, ay2 - ay1) + max(0, bx2 - bx1) * max(0, by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def anime_head_model_path(cache_dir: Path) -> Path:
    return cache_dir / "anime_detectors" / ANIME_HEAD_FILE


def anime_person_model_path(cache_dir: Path) -> Path:
    return cache_dir / "anime_detectors" / ANIME_PERSON_FILE


def ocr_det_model_path(cache_dir: Path) -> Path:
    return cache_dir / "logo_detectors" / OCR_DET_FILE


def watermark_yolo_model_path(cache_dir: Path) -> Path:
    return cache_dir / "logo_detectors" / WATERMARK_YOLO_FILE


def _letterbox_yolo(image: Image.Image, target_side: int = YOLO_INPUT_SIDE) -> tuple[FloatArray, float, int, int]:
    width, height = image.size
    scale = min(target_side / max(1, width), target_side / max(1, height))
    resized_w = max(1, round(width * scale))
    resized_h = max(1, round(height * scale))
    resized = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
    pad_x = (target_side - resized_w) // 2
    pad_y = (target_side - resized_h) // 2
    canvas = Image.new("RGB", (target_side, target_side), (YOLO_PAD_VALUE, YOLO_PAD_VALUE, YOLO_PAD_VALUE))
    canvas.paste(resized, (pad_x, pad_y))
    array = np.asarray(canvas, dtype=np.float32) / 255.0
    tensor = np.transpose(array, (2, 0, 1))[np.newaxis, :, :, :]
    return np.ascontiguousarray(tensor, dtype=np.float32), scale, pad_x, pad_y


def _greedy_nms(boxes: list[DetectionBox], iou_threshold: float) -> list[DetectionBox]:
    ordered = sorted(boxes, key=lambda box: box.score, reverse=True)
    kept: list[DetectionBox] = []
    for candidate in ordered:
        if all(box_iou(candidate, existing) <= iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


def _decode_yolo_predictions(
    raw_output: FloatArray,
    *,
    width: int,
    height: int,
    scale: float,
    pad_x: int,
    pad_y: int,
    conf_threshold: float,
    iou_threshold: float,
) -> list[DetectionBox]:
    squeezed = raw_output[0] if raw_output.ndim == 3 else raw_output
    if squeezed.ndim != 2:
        return []
    if squeezed.shape[0] < squeezed.shape[1] or (squeezed.shape[1] < 5 <= squeezed.shape[0]):
        preds = squeezed.T
    else:
        preds = squeezed
    if preds.shape[1] < 5:
        return []

    class_scores = preds[:, 4:]
    best_scores = class_scores.max(axis=1)
    keep_mask = best_scores >= conf_threshold
    if not bool(keep_mask.any()):
        return []

    selected = preds[keep_mask]
    scores = best_scores[keep_mask]
    xc, yc, bw, bh = selected[:, 0], selected[:, 1], selected[:, 2], selected[:, 3]
    x1s = np.clip((xc - bw / 2.0 - pad_x) / scale, 0.0, float(width))
    y1s = np.clip((yc - bh / 2.0 - pad_y) / scale, 0.0, float(height))
    x2s = np.clip((xc + bw / 2.0 - pad_x) / scale, 0.0, float(width))
    y2s = np.clip((yc + bh / 2.0 - pad_y) / scale, 0.0, float(height))

    boxes = [
        DetectionBox(int(round(x1)), int(round(y1)), int(round(x2)), int(round(y2)), float(score))
        for x1, y1, x2, y2, score in zip(x1s.tolist(), y1s.tolist(), x2s.tolist(), y2s.tolist(), scores.tolist())
        if x2 > x1 + 1.0 and y2 > y1 + 1.0
    ]
    return _greedy_nms(boxes, iou_threshold)


def detect_yolo_boxes(
    session: OnnxSession,
    image: Image.Image,
    *,
    conf_threshold: float,
    iou_threshold: float = YOLO_DEFAULT_IOU_THRESHOLD,
) -> list[DetectionBox]:
    rgb = image.convert("RGB")
    input_meta = session.inputs[0]
    target_side = input_meta.shape[2] if len(input_meta.shape) >= 4 and isinstance(input_meta.shape[2], int) else YOLO_INPUT_SIDE
    tensor, scale, pad_x, pad_y = _letterbox_yolo(rgb, target_side)
    outputs = session.run({input_meta.name: tensor})
    if not outputs:
        return []
    return _decode_yolo_predictions(
        outputs[0],
        width=rgb.width,
        height=rgb.height,
        scale=scale,
        pad_x=pad_x,
        pad_y=pad_y,
        conf_threshold=conf_threshold,
        iou_threshold=iou_threshold,
    )


def _round_up_to_multiple(value: int, multiple: int) -> int:
    return max(multiple, ((value + multiple - 1) // multiple) * multiple)


def _run_dbnet_tile(session: OnnxSession, tile: Image.Image, max_side: int) -> MaskArray:
    orig_w, orig_h = tile.size
    longest = max(orig_w, orig_h)
    if longest > max_side:
        scale = max_side / longest
        scaled_w = max(1, round(orig_w * scale))
        scaled_h = max(1, round(orig_h * scale))
        work = tile.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
    else:
        scaled_w, scaled_h = orig_w, orig_h
        work = tile

    pad_w = _round_up_to_multiple(scaled_w, OCR_STRIDE)
    pad_h = _round_up_to_multiple(scaled_h, OCR_STRIDE)
    canvas = Image.new("RGB", (pad_w, pad_h), (0, 0, 0))
    canvas.paste(work, (0, 0))

    rgb = np.asarray(canvas, dtype=np.float32) / 255.0
    bgr = rgb[:, :, ::-1]
    chw = (np.transpose(bgr, (2, 0, 1)) - OCR_MEAN) / OCR_STD
    tensor = np.ascontiguousarray(chw[np.newaxis, :, :, :], dtype=np.float32)

    outputs = session.run({session.inputs[0].name: tensor})
    if not outputs:
        return np.zeros((orig_h, orig_w), dtype=np.uint8)
    prob_map = outputs[0]
    if prob_map.ndim == 4:
        prob_2d = prob_map[0, 0]
    elif prob_map.ndim == 3:
        prob_2d = prob_map[0]
    else:
        prob_2d = prob_map
    cropped_prob = prob_2d[:scaled_h, :scaled_w]
    binary: MaskArray = np.where(cropped_prob >= OCR_PROB_THRESHOLD, np.uint8(255), np.uint8(0))
    if (scaled_w, scaled_h) != (orig_w, orig_h):
        resized = Image.fromarray(binary, mode="L").resize((orig_w, orig_h), Image.Resampling.NEAREST)
        return np.asarray(resized, dtype=np.uint8)
    return binary


def _edge_tile_boxes(width: int, height: int) -> list[tuple[CropBox, int]]:
    cw = max(1, min(width, round(width * OCR_CORNER_WIDTH_FRACTION)))
    ch = max(1, min(height, round(height * OCR_CORNER_HEIGHT_FRACTION)))
    sh = max(1, min(height, round(height * OCR_STRIP_HEIGHT_FRACTION)))
    return [
        ((0, 0, cw, ch), OCR_CORNER_MAX_SIDE),
        ((width - cw, 0, width, ch), OCR_CORNER_MAX_SIDE),
        ((0, height - ch, cw, height), OCR_CORNER_MAX_SIDE),
        ((width - cw, height - ch, width, height), OCR_CORNER_MAX_SIDE),
        ((0, 0, width, sh), OCR_STRIP_MAX_WIDTH),
        ((0, height - sh, width, height), OCR_STRIP_MAX_WIDTH),
    ]


def is_in_edge_artifact_zone(box: CropBox, width: int, height: int) -> bool:
    x1, y1, x2, y2 = box
    area = max(0, x2 - x1) * max(0, y2 - y1)
    total_area = max(1, width * height)
    if area <= 0 or area / total_area > MAX_ARTIFACT_AREA_FRACTION:
        return False
    cx = (x1 + x2) / 2.0
    cy = (y1 + y2) / 2.0
    near_x = cx <= width * EDGE_MARGIN_X_FRACTION or cx >= width * (1.0 - EDGE_MARGIN_X_FRACTION)
    near_y = cy <= height * EDGE_MARGIN_Y_FRACTION or cy >= height * (1.0 - EDGE_MARGIN_Y_FRACTION)
    return near_x or near_y


def filter_and_unclip_edge_mask(raw_binary: MaskArray) -> MaskArray:
    height, width = raw_binary.shape
    labeled, count = ndimage.label(raw_binary > 0)
    if count == 0:
        return np.zeros((height, width), dtype=np.uint8)

    slices = ndimage.find_objects(labeled)
    filtered = np.zeros((height, width), dtype=np.uint8)
    max_unclip = TEXT_UNCLIP_MIN_PX
    for label_id, obj_slice in enumerate(slices, start=1):
        if obj_slice is None:
            continue
        ys, xs = obj_slice
        y1, y2 = int(ys.start), int(ys.stop)
        x1, x2 = int(xs.start), int(xs.stop)
        component = labeled[ys, xs] == label_id
        if int(component.sum()) < MIN_TEXT_COMPONENT_PIXELS:
            continue
        if not is_in_edge_artifact_zone((x1, y1, x2, y2), width, height):
            continue
        filtered[ys, xs] = np.where(component, np.uint8(255), filtered[ys, xs])
        component_unclip = round(min(y2 - y1, x2 - x1) * TEXT_UNCLIP_HEIGHT_RATIO)
        max_unclip = max(max_unclip, min(TEXT_UNCLIP_MAX_PX, max(TEXT_UNCLIP_MIN_PX, component_unclip)))

    if not bool(filtered.any()):
        return filtered
    kernel_size = max_unclip * 2 + 1
    dilated: MaskArray = np.asarray(ndimage.maximum_filter(filtered, size=kernel_size), dtype=np.uint8)
    return dilated


def detect_edge_text_mask(session: OnnxSession, image: Image.Image) -> MaskArray:
    rgb = image.convert("RGB")
    width, height = rgb.size
    combined = np.zeros((height, width), dtype=np.uint8)
    for (x1, y1, x2, y2), max_side in _edge_tile_boxes(width, height):
        tile_mask = _run_dbnet_tile(session, rgb.crop((x1, y1, x2, y2)), max_side)
        combined[y1:y2, x1:x2] = np.maximum(combined[y1:y2, x1:x2], tile_mask)
    return filter_and_unclip_edge_mask(combined)


def detect_edge_watermark_mask(
    session: OnnxSession,
    image: Image.Image,
    *,
    conf_threshold: float = WATERMARK_YOLO_THRESHOLD,
) -> MaskArray:
    rgb = image.convert("RGB")
    width, height = rgb.size
    mask = np.zeros((height, width), dtype=np.uint8)
    for box in detect_yolo_boxes(session, rgb, conf_threshold=conf_threshold):
        if is_in_edge_artifact_zone(box.as_crop_box, width, height):
            pad = TEXT_UNCLIP_MIN_PX
            x1 = max(0, box.x1 - pad)
            y1 = max(0, box.y1 - pad)
            x2 = min(width, box.x2 + pad)
            y2 = min(height, box.y2 + pad)
            mask[y1:y2, x1:x2] = 255
    return mask


def merge_edge_artifact_masks(*masks: MaskArray) -> MaskArray:
    if not masks:
        return np.zeros((1, 1), dtype=np.uint8)
    return np.asarray(np.maximum.reduce(masks), dtype=np.uint8)
