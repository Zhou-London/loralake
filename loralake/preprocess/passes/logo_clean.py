import json
import math
from collections.abc import Callable, Collection, Iterable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import NotRequired, Self, TypedDict

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from ...core.dataset import CropBox, Record
from ...core.errors import LoralakeError
from ...core.files import replaced_atomically, write_text_atomically
from ...core.images import WEBP_METHOD, open_image, to_rgb_or_rgba
from ...core.jsonio import parse_json
from ...core.net import Progress, RemoteFile, RequestError
from ..fingerprint import file_signature, open_on_white
from ..pipeline import DatasetState, PassRuntime
from ..state import (
    DEFAULT_LOGO_CLEAN_MAX_CROP_LOSS,
    LOGO_CLEAN_INPAINT_AND_MASK,
    LOGO_CLEAN_OFF,
    LogoCleanMode,
)
from .lama_model import LAMA_MANGA_MODEL, inpaint_masked_regions, lama_model_path
from .onnx_detectors import (
    ANIME_HEAD_DEFAULT_THRESHOLD,
    ANIME_HEAD_MODEL,
    ANIME_PERSON_DEFAULT_THRESHOLD,
    ANIME_PERSON_MODEL,
    OCR_DET_MODEL,
    WATERMARK_YOLO_MODEL,
    DetectionBox,
    MaskArray,
    anime_head_model_path,
    anime_person_model_path,
    detect_edge_text_mask,
    detect_edge_watermark_mask,
    detect_yolo_boxes,
    merge_edge_artifact_masks,
    ocr_det_model_path,
    watermark_yolo_model_path,
)
from .onnx_runtime import onnx_session

CACHE_FILE = ".logo_cache.json"
CACHE_VERSION = 1
CACHE_SAVE_INTERVAL = 25
RAW_LOGO_MASKS_DIR = ".logo_masks"
CLEAN_IMAGES_DIR = ".logo_clean"
LOSS_MASK_DILATION_KERNEL = 17
LOSS_MASK_FEATHER_RADIUS = 4.0
CLEAN_IMAGE_WEBP_QUALITY = 95

CROP_CLUSTER_MERGE_KERNEL = 25
CLUSTER_WORK_MAX_SIDE = 1024
LOGO_CROP_MARGIN_PX = 4
LOGO_CROP_MIN_SIDE = 64
MAX_CROP_SIDE_CANDIDATES = 10
HEAD_PROTECTION_TOP_RATIO = 0.15
HEAD_PROTECTION_SIDE_RATIO = 0.05
HEAD_PROTECTION_BOTTOM_RATIO = 0.05
MAX_PERSON_CROP_LOSS = 0.05
AREA_LOSS_EPSILON = 1e-9

LOGO_ARTIFACT_TAGS = frozenset({
    "logo",
    "copyright_notice",
    "company_name",
    "watermark",
    "sample_watermark",
})


class LogoCleanEntry(TypedDict):
    sig: str
    has_logo: bool
    mask_file: str | None
    clean_file: str | None
    heads: NotRequired[list[list[int]]]
    persons: NotRequired[list[list[int]]]
    clean_crop_box: NotRequired[list[int] | None]


class LogoCleanCacheJson(TypedDict):
    version: int
    images: dict[str, LogoCleanEntry]


@dataclass(frozen=True)
class LogoCropPlan:
    crop_box: CropBox | None
    remaining_mask: MaskArray
    area_loss: float

    @property
    def has_remaining_artifacts(self) -> bool:
        return bool(self.remaining_mask.any())


def _save_mask_png(mask: Image.Image, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with replaced_atomically(target) as partial:
        mask.save(partial, "PNG")


def _save_clean_webp(image: Image.Image, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with replaced_atomically(target) as partial:
        to_rgb_or_rgba(image, allow_alpha=False).save(
            partial, "WEBP", quality=CLEAN_IMAGE_WEBP_QUALITY, method=WEBP_METHOD,
        )


def _decode_crop_box(raw: list[int] | None) -> CropBox | None:
    if raw is None or len(raw) != 4:
        return None
    x1, y1, x2, y2 = (int(v) for v in raw)
    return (x1, y1, x2, y2) if x2 > x1 and y2 > y1 else None


def _decode_boxes(raw_boxes: Sequence[Sequence[int]]) -> list[CropBox]:
    boxes: list[CropBox] = []
    for raw in raw_boxes:
        if len(raw) == 4:
            x1, y1, x2, y2 = (int(v) for v in raw)
            if x2 > x1 and y2 > y1:
                boxes.append((x1, y1, x2, y2))
    return boxes


def _as_crop_box(box: DetectionBox | CropBox) -> CropBox:
    return box.as_crop_box if isinstance(box, DetectionBox) else box


def _artifact_clusters(binary_mask: MaskArray) -> list[tuple[CropBox, int]]:
    height, width = binary_mask.shape
    longest = max(height, width)
    if longest > CLUSTER_WORK_MAX_SIDE:
        stride = math.ceil(longest / CLUSTER_WORK_MAX_SIDE)
        pad_h = (stride - height % stride) % stride
        pad_w = (stride - width % stride) % stride
        padded = np.pad(binary_mask, ((0, pad_h), (0, pad_w)), mode="constant") if (pad_h or pad_w) else binary_mask
        pooled = padded.reshape(
            padded.shape[0] // stride, stride, padded.shape[1] // stride, stride,
        ).max(axis=(1, 3))
        kernel = max(3, (CROP_CLUSTER_MERGE_KERNEL // stride) | 1)
        merged: MaskArray = np.asarray(ndimage.maximum_filter(pooled, size=kernel), dtype=np.uint8)
    else:
        stride = 1
        merged = np.asarray(
            ndimage.maximum_filter(binary_mask, size=CROP_CLUSTER_MERGE_KERNEL),
            dtype=np.uint8,
        )
    labeled, count = ndimage.label(merged > 0)
    if count == 0:
        return []
    clusters: list[tuple[CropBox, int]] = []
    for obj_slice in ndimage.find_objects(labeled):
        if obj_slice is None:
            continue
        ys, xs = obj_slice
        y_start = int(ys.start) * stride
        y_stop = min(height, int(ys.stop) * stride)
        x_start = int(xs.start) * stride
        x_stop = min(width, int(xs.stop) * stride)
        sub_mask = binary_mask[y_start:y_stop, x_start:x_stop]
        nz_y, nz_x = np.nonzero(sub_mask > 0)
        if nz_y.size == 0:
            continue
        x1 = x_start + int(nz_x.min())
        y1 = y_start + int(nz_y.min())
        x2 = x_start + int(nz_x.max()) + 1
        y2 = y_start + int(nz_y.max()) + 1
        clusters.append(((x1, y1, x2, y2), int(nz_y.size)))
    return clusters


def _protected_head_box(head: CropBox, width: int, height: int) -> CropBox:
    hx1, hy1, hx2, hy2 = head
    hw = max(1, hx2 - hx1)
    hh = max(1, hy2 - hy1)
    pad_x = round(hw * HEAD_PROTECTION_SIDE_RATIO)
    pad_top = round(hh * HEAD_PROTECTION_TOP_RATIO)
    pad_bottom = round(hh * HEAD_PROTECTION_BOTTOM_RATIO)
    return (
        max(0, hx1 - pad_x),
        max(0, hy1 - pad_top),
        min(width, hx2 + pad_x),
        min(height, hy2 + pad_bottom),
    )


def _intersection_area(a: CropBox, b: CropBox) -> int:
    inter_w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    inter_h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    return inter_w * inter_h


def _respects_subject_boxes(
    candidate: CropBox,
    protected_heads: Sequence[CropBox],
    persons: Sequence[CropBox],
) -> bool:
    x1, y1, x2, y2 = candidate
    for hx1, hy1, hx2, hy2 in protected_heads:
        if x1 > hx1 or y1 > hy1 or x2 < hx2 or y2 < hy2:
            return False
    for person in persons:
        px1, py1, px2, py2 = person
        person_area = max(0, px2 - px1) * max(0, py2 - py1)
        if person_area <= 0:
            continue
        kept_area = _intersection_area(candidate, person)
        if 1.0 - (kept_area / person_area) > MAX_PERSON_CROP_LOSS + AREA_LOSS_EPSILON:
            return False
    return True


def _is_cluster_eliminated(cluster_box: CropBox, candidate: CropBox) -> bool:
    bx1, by1, bx2, by2 = cluster_box
    x1, y1, x2, y2 = candidate
    return bx2 <= x1 or bx1 >= x2 or by2 <= y1 or by1 >= y2


def _prune_side_cuts(values: Iterable[int], *, keep_largest: bool) -> list[int]:
    unique = sorted(set(values))
    if len(unique) <= MAX_CROP_SIDE_CANDIDATES:
        return unique
    return unique[-MAX_CROP_SIDE_CANDIDATES:] if keep_largest else unique[:MAX_CROP_SIDE_CANDIDATES]


def plan_logo_crop(
    binary_mask: MaskArray,
    heads: Sequence[DetectionBox | CropBox] = (),
    persons: Sequence[DetectionBox | CropBox] = (),
    *,
    max_crop_loss: float = DEFAULT_LOGO_CLEAN_MAX_CROP_LOSS,
    margin_px: int = LOGO_CROP_MARGIN_PX,
) -> LogoCropPlan:
    if max_crop_loss <= 0.0 or not bool(binary_mask.any()):
        return LogoCropPlan(crop_box=None, remaining_mask=binary_mask, area_loss=0.0)

    height, width = binary_mask.shape
    if width <= LOGO_CROP_MIN_SIDE or height <= LOGO_CROP_MIN_SIDE:
        return LogoCropPlan(crop_box=None, remaining_mask=binary_mask, area_loss=0.0)

    clusters = _artifact_clusters(binary_mask)
    if not clusters:
        return LogoCropPlan(crop_box=None, remaining_mask=binary_mask, area_loss=0.0)

    protected_heads = [_protected_head_box(_as_crop_box(head), width, height) for head in heads]
    person_boxes = [_as_crop_box(person) for person in persons]

    max_cut_x = width * max_crop_loss + AREA_LOSS_EPSILON
    max_cut_y = height * max_crop_loss + AREA_LOSS_EPSILON
    x1_cuts = [
        0,
        *_prune_side_cuts(
            (min(width, bx2 + margin_px) for (_, _, bx2, _), _ in clusters if 0 < bx2 + margin_px <= max_cut_x),
            keep_largest=True,
        ),
    ]
    x2_cuts = [
        width,
        *_prune_side_cuts(
            (max(0, bx1 - margin_px) for (bx1, _, _, _), _ in clusters if 0 < width - (bx1 - margin_px) <= max_cut_x),
            keep_largest=False,
        ),
    ]
    y1_cuts = [
        0,
        *_prune_side_cuts(
            (min(height, by2 + margin_px) for (_, _, _, by2), _ in clusters if 0 < by2 + margin_px <= max_cut_y),
            keep_largest=True,
        ),
    ]
    y2_cuts = [
        height,
        *_prune_side_cuts(
            (max(0, by1 - margin_px) for (_, by1, _, _), _ in clusters if 0 < height - (by1 - margin_px) <= max_cut_y),
            keep_largest=False,
        ),
    ]

    total_area = width * height
    best_score: tuple[int, float, int] | None = None
    best_box: CropBox | None = None
    best_loss = 0.0

    for x1 in x1_cuts:
        for x2 in x2_cuts:
            crop_w = x2 - x1
            if crop_w < LOGO_CROP_MIN_SIDE:
                continue
            if 1.0 - (crop_w / width) > max_crop_loss + AREA_LOSS_EPSILON:
                continue
            for y1 in y1_cuts:
                for y2 in y2_cuts:
                    if x1 == 0 and y1 == 0 and x2 == width and y2 == height:
                        continue
                    crop_h = y2 - y1
                    if crop_h < LOGO_CROP_MIN_SIDE:
                        continue
                    area_loss = 1.0 - (crop_w * crop_h) / total_area
                    if area_loss > max_crop_loss + AREA_LOSS_EPSILON:
                        continue
                    candidate: CropBox = (x1, y1, x2, y2)
                    if not _respects_subject_boxes(candidate, protected_heads, person_boxes):
                        continue
                    removed_pixels = sum(
                        pixels for cluster_box, pixels in clusters if _is_cluster_eliminated(cluster_box, candidate)
                    )
                    if removed_pixels <= 0:
                        continue
                    trimmed_sides = int(x1 > 0) + int(y1 > 0) + int(x2 < width) + int(y2 < height)
                    score = (-removed_pixels, area_loss, trimmed_sides)
                    if best_score is None or score < best_score:
                        best_score = score
                        best_box = candidate
                        best_loss = area_loss

    if best_box is None:
        return LogoCropPlan(crop_box=None, remaining_mask=binary_mask, area_loss=0.0)

    bx1, by1, bx2, by2 = best_box
    remaining = np.ascontiguousarray(binary_mask[by1:by2, bx1:bx2], dtype=np.uint8)
    return LogoCropPlan(crop_box=best_box, remaining_mask=remaining, area_loss=best_loss)


def _missing_files(required: dict[Path, RemoteFile]) -> dict[Path, RemoteFile]:
    return {path: remote for path, remote in required.items() if not path.exists()}


def _detect_model_files(cache_dir: Path) -> dict[Path, RemoteFile]:
    return _missing_files({
        ocr_det_model_path(cache_dir): OCR_DET_MODEL,
        watermark_yolo_model_path(cache_dir): WATERMARK_YOLO_MODEL,
    })


def _subject_model_files(cache_dir: Path) -> dict[Path, RemoteFile]:
    return _missing_files({
        anime_head_model_path(cache_dir): ANIME_HEAD_MODEL,
        anime_person_model_path(cache_dir): ANIME_PERSON_MODEL,
    })


def _inpaint_model_files(cache_dir: Path) -> dict[Path, RemoteFile]:
    return _missing_files({lama_model_path(cache_dir): LAMA_MANGA_MODEL})


def model_files_to_download(
    cache_dir: Path,
    mode: LogoCleanMode,
    *,
    max_crop_loss: float = DEFAULT_LOGO_CLEAN_MAX_CROP_LOSS,
) -> dict[Path, RemoteFile]:
    if mode == LOGO_CLEAN_OFF:
        return {}
    missing = _detect_model_files(cache_dir)
    if max_crop_loss > 0.0:
        missing |= _subject_model_files(cache_dir)
    if mode == LOGO_CLEAN_INPAINT_AND_MASK:
        missing |= _inpaint_model_files(cache_dir)
    return missing


def _crop_mask_to_box(mask_image: Image.Image, crop_box: CropBox, orig_size: tuple[int, int]) -> Image.Image:
    orig_w, orig_h = orig_size
    mask_w, mask_h = mask_image.size
    x1, y1, x2, y2 = crop_box
    if (mask_w, mask_h) == (orig_w, orig_h):
        return mask_image.crop(crop_box)
    sx = mask_w / max(1, orig_w)
    sy = mask_h / max(1, orig_h)
    mx1 = max(0, min(mask_w - 1, int(math.floor(x1 * sx))))
    my1 = max(0, min(mask_h - 1, int(math.floor(y1 * sy))))
    mx2 = max(mx1 + 1, min(mask_w, int(math.ceil(x2 * sx))))
    my2 = max(my1 + 1, min(mask_h, int(math.ceil(y2 * sy))))
    return mask_image.crop((mx1, my1, mx2, my2))


def _crop_base_mask_if_active(
    base_mask_path: Path,
    crop_box: CropBox,
    orig_size: tuple[int, int],
    target_path: Path,
) -> Path | None:
    src_mtime = base_mask_path.stat().st_mtime_ns
    if target_path.is_file() and target_path.stat().st_mtime_ns >= src_mtime:
        return target_path
    with open_image(base_mask_path) as raw_base:
        cropped = _crop_mask_to_box(raw_base.convert("L"), crop_box, orig_size)
        if int(np.asarray(cropped, dtype=np.uint8).min()) >= 255:
            return None
        _save_mask_png(cropped, target_path)
        return target_path


def build_logo_loss_mask(
    raw_logo_mask_path: Path,
    target_path: Path,
    *,
    base_mask_path: Path | None = None,
    crop_box: CropBox | None = None,
) -> Path:
    newest_src_mtime = raw_logo_mask_path.stat().st_mtime_ns
    if base_mask_path is not None and base_mask_path.is_file():
        newest_src_mtime = max(newest_src_mtime, base_mask_path.stat().st_mtime_ns)
    if target_path.is_file() and target_path.stat().st_mtime_ns >= newest_src_mtime:
        return target_path

    with open_image(raw_logo_mask_path) as raw_logo:
        raw_l = raw_logo.convert("L")
        orig_size = raw_l.size
        active_logo = raw_l.crop(crop_box) if crop_box is not None else raw_l
        logo_arr = np.asarray(active_logo, dtype=np.uint8)
        dilated_arr = np.asarray(ndimage.maximum_filter(logo_arr, size=LOSS_MASK_DILATION_KERNEL), dtype=np.uint8)
        feathered = Image.fromarray(dilated_arr, mode="L").filter(ImageFilter.GaussianBlur(LOSS_MASK_FEATHER_RADIUS))
        logo_weight = 1.0 - (np.asarray(feathered, dtype=np.float32) / 255.0)

    if base_mask_path is not None and base_mask_path.is_file():
        with open_image(base_mask_path) as raw_base:
            base_l = raw_base.convert("L")
            if crop_box is not None:
                base_l = _crop_mask_to_box(base_l, crop_box, orig_size)
            if base_l.size != (logo_weight.shape[1], logo_weight.shape[0]):
                base_l = base_l.resize((logo_weight.shape[1], logo_weight.shape[0]), Image.Resampling.BILINEAR)
            base_weight = np.asarray(base_l, dtype=np.float32) / 255.0
        combined = np.clip(base_weight * logo_weight, 0.0, 1.0)
    else:
        combined = np.clip(logo_weight, 0.0, 1.0)

    mask_uint8 = np.rint(combined * 255.0).astype(np.uint8)
    _save_mask_png(Image.fromarray(mask_uint8, mode="L"), target_path)
    return target_path


type _PlanCacheKey = tuple[str, str, tuple[CropBox, ...], tuple[CropBox, ...], float]
type _PlanSummary = tuple[CropBox | None, bool, tuple[int, int]]
_LOGO_CACHE_MEM: dict[str, tuple[str, dict[str, LogoCleanEntry]]] = {}
_PLAN_SUMMARY_MEM: dict[_PlanCacheKey, _PlanSummary] = {}


@dataclass
class LogoCleanCache:
    of_image: dict[str, LogoCleanEntry] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        path = dataset_dir / CACHE_FILE
        try:
            key = str(path.resolve())
            sig = file_signature(path)
            if (cached := _LOGO_CACHE_MEM.get(key)) is not None and cached[0] == sig:
                return cls(dict(cached[1]))
            saved = parse_json(path.read_text(encoding="utf-8"), LogoCleanCacheJson)
            if saved["version"] == CACHE_VERSION:
                _LOGO_CACHE_MEM[key] = (sig, saved["images"])
                return cls(dict(saved["images"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return cls()

    def save(self, dataset_dir: Path) -> None:
        path = dataset_dir / CACHE_FILE
        saved: LogoCleanCacheJson = {"version": CACHE_VERSION, "images": self.of_image}
        write_text_atomically(
            path,
            json.dumps(saved, ensure_ascii=False, separators=(",", ":")),
        )
        _LOGO_CACHE_MEM[str(path.resolve())] = (file_signature(path), dict(self.of_image))

    def of(self, key: str, image_path: Path) -> LogoCleanEntry | None:
        entry = self.of_image.get(key)
        return entry if entry and entry["sig"] == file_signature(image_path) else None

    def raw_mask_path(self, dataset_dir: Path, key: str, image_path: Path) -> Path | None:
        entry = self.of(key, image_path)
        if not entry or not entry["has_logo"] or not entry["mask_file"]:
            return None
        path = dataset_dir / RAW_LOGO_MASKS_DIR / entry["mask_file"]
        return path if path.is_file() else None

    def clean_image_path(
        self,
        dataset_dir: Path,
        key: str,
        image_path: Path,
        *,
        expected_crop_box: CropBox | None = None,
    ) -> Path | None:
        entry = self.of(key, image_path)
        if not entry or not entry["has_logo"] or not entry["clean_file"]:
            return None
        if _decode_crop_box(entry.get("clean_crop_box")) != expected_crop_box:
            return None
        path = dataset_dir / CLEAN_IMAGES_DIR / entry["clean_file"]
        return path if path.is_file() else None


def _needs_detection(cache: LogoCleanCache, dataset_dir: Path, record: Record) -> bool:
    entry = cache.of(record.key, dataset_dir / record.file)
    if entry is None:
        return True
    return entry["has_logo"] and (
        entry["mask_file"] is None or not (dataset_dir / RAW_LOGO_MASKS_DIR / entry["mask_file"]).is_file()
    )


def _needs_subject_detection(
    cache: LogoCleanCache,
    dataset_dir: Path,
    record: Record,
    max_crop_loss: float,
) -> bool:
    if max_crop_loss <= 0.0:
        return False
    entry = cache.of(record.key, dataset_dir / record.file)
    if entry is None or not entry["has_logo"]:
        return False
    return "heads" not in entry or "persons" not in entry


def _plan_for_entry(
    raw_mask_path: Path,
    entry: LogoCleanEntry,
    max_crop_loss: float,
) -> tuple[LogoCropPlan, tuple[int, int]]:
    with open_image(raw_mask_path) as mask_img:
        binary_mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
    orig_size = (int(binary_mask.shape[1]), int(binary_mask.shape[0]))
    if max_crop_loss <= 0.0 or "heads" not in entry or "persons" not in entry:
        return LogoCropPlan(crop_box=None, remaining_mask=binary_mask, area_loss=0.0), orig_size
    heads = _decode_boxes(entry["heads"])
    persons = _decode_boxes(entry["persons"])
    plan = plan_logo_crop(binary_mask, heads, persons, max_crop_loss=max_crop_loss)
    cache_key: _PlanCacheKey = (
        str(raw_mask_path.resolve()),
        file_signature(raw_mask_path),
        tuple(heads),
        tuple(persons),
        max_crop_loss,
    )
    _PLAN_SUMMARY_MEM[cache_key] = (plan.crop_box, plan.has_remaining_artifacts, orig_size)
    return plan, orig_size


def _cached_plan_summary(
    raw_mask_path: Path,
    entry: LogoCleanEntry,
    max_crop_loss: float,
) -> _PlanSummary:
    if max_crop_loss <= 0.0 or "heads" not in entry or "persons" not in entry:
        cache_key: _PlanCacheKey = (str(raw_mask_path.resolve()), file_signature(raw_mask_path), (), (), 0.0)
        if (cached := _PLAN_SUMMARY_MEM.get(cache_key)) is not None:
            return cached
        with open_image(raw_mask_path) as mask_img:
            orig_size = mask_img.size
        summary: _PlanSummary = (None, True, orig_size)
        _PLAN_SUMMARY_MEM[cache_key] = summary
        return summary
    heads = tuple(_decode_boxes(entry["heads"]))
    persons = tuple(_decode_boxes(entry["persons"]))
    cache_key = (str(raw_mask_path.resolve()), file_signature(raw_mask_path), heads, persons, max_crop_loss)
    if (cached := _PLAN_SUMMARY_MEM.get(cache_key)) is not None:
        return cached
    plan, orig_size = _plan_for_entry(raw_mask_path, entry, max_crop_loss)
    return (plan.crop_box, plan.has_remaining_artifacts, orig_size)


def _needs_inpaint(
    cache: LogoCleanCache,
    dataset_dir: Path,
    record: Record,
    mode: LogoCleanMode,
    max_crop_loss: float,
) -> bool:
    if mode != LOGO_CLEAN_INPAINT_AND_MASK:
        return False
    image_path = dataset_dir / record.file
    entry = cache.of(record.key, image_path)
    if entry is None or not entry["has_logo"] or not entry["mask_file"]:
        return False
    raw_mask_path = dataset_dir / RAW_LOGO_MASKS_DIR / entry["mask_file"]
    if not raw_mask_path.is_file():
        return False
    crop_box, has_remaining, _ = _cached_plan_summary(raw_mask_path, entry, max_crop_loss)
    if not has_remaining:
        return False
    if _decode_crop_box(entry.get("clean_crop_box")) != crop_box:
        return True
    return entry["clean_file"] is None or not (dataset_dir / CLEAN_IMAGES_DIR / entry["clean_file"]).is_file()


def _detect_and_clean_images(
    dataset_dir: Path,
    records: Collection[Record],
    cache_dir: Path,
    mode: LogoCleanMode,
    max_crop_loss: float,
    on_detect_progress: Progress,
    on_subject_progress: Progress,
    on_inpaint_progress: Progress,
    ensure_files: Callable[[str, dict[Path, RemoteFile]], None] | None = None,
) -> None:
    cache = LogoCleanCache.load(dataset_dir)
    pending_detect = [record for record in records if _needs_detection(cache, dataset_dir, record)]
    masks_dir = dataset_dir / RAW_LOGO_MASKS_DIR
    clean_dir = dataset_dir / CLEAN_IMAGES_DIR
    updated = False

    if pending_detect:
        if (to_download := _detect_model_files(cache_dir)) and ensure_files is not None:
            ensure_files("logo detect model", to_download)
        done = 0
        try:
            with (
                onnx_session(ocr_det_model_path(cache_dir)) as ocr_session,
                onnx_session(watermark_yolo_model_path(cache_dir)) as wm_session,
            ):
                for record in pending_detect:
                    image_path = dataset_dir / record.file
                    sig = file_signature(image_path)
                    image = open_on_white(image_path)
                    text_mask: MaskArray = detect_edge_text_mask(ocr_session, image)
                    wm_mask: MaskArray = detect_edge_watermark_mask(wm_session, image)
                    merged = merge_edge_artifact_masks(text_mask, wm_mask)
                    has_logo = bool(merged.any())
                    mask_file: str | None = None
                    if has_logo:
                        mask_file = f"{record.key}.png"
                        _save_mask_png(Image.fromarray(merged, mode="L"), masks_dir / mask_file)
                    cache.of_image[record.key] = {
                        "sig": sig,
                        "has_logo": has_logo,
                        "mask_file": mask_file,
                        "clean_file": None,
                    }
                    updated = True
                    done += 1
                    if done % CACHE_SAVE_INTERVAL == 0:
                        cache.save(dataset_dir)
                    on_detect_progress(done, len(pending_detect))
        finally:
            if updated:
                cache.save(dataset_dir)

    pending_subject = [
        record for record in records if _needs_subject_detection(cache, dataset_dir, record, max_crop_loss)
    ]
    if pending_subject:
        if (to_download := _subject_model_files(cache_dir)) and ensure_files is not None:
            ensure_files("logo crop subject model", to_download)
        done = 0
        subject_updated = False
        try:
            with (
                onnx_session(anime_head_model_path(cache_dir)) as head_session,
                onnx_session(anime_person_model_path(cache_dir)) as person_session,
            ):
                for record in pending_subject:
                    image_path = dataset_dir / record.file
                    entry = cache.of(record.key, image_path)
                    if entry is None:
                        continue
                    image = open_on_white(image_path)
                    heads = detect_yolo_boxes(head_session, image, conf_threshold=ANIME_HEAD_DEFAULT_THRESHOLD)
                    persons = detect_yolo_boxes(person_session, image, conf_threshold=ANIME_PERSON_DEFAULT_THRESHOLD)
                    cache.of_image[record.key] = {
                        **entry,
                        "heads": [list(box.as_crop_box) for box in heads],
                        "persons": [list(box.as_crop_box) for box in persons],
                    }
                    subject_updated = True
                    done += 1
                    if done % CACHE_SAVE_INTERVAL == 0:
                        cache.save(dataset_dir)
                    on_subject_progress(done, len(pending_subject))
        finally:
            if subject_updated:
                cache.save(dataset_dir)

    pending_inpaint = [
        record for record in records if _needs_inpaint(cache, dataset_dir, record, mode, max_crop_loss)
    ]
    if pending_inpaint:
        if (to_download := _inpaint_model_files(cache_dir)) and ensure_files is not None:
            ensure_files("logo inpaint model", to_download)
        done = 0
        inpaint_updated = False
        try:
            with onnx_session(lama_model_path(cache_dir)) as lama_session:
                for record in pending_inpaint:
                    image_path = dataset_dir / record.file
                    entry = cache.of(record.key, image_path)
                    if entry is None or not entry["mask_file"]:
                        continue
                    raw_mask_path = masks_dir / entry["mask_file"]
                    if not raw_mask_path.is_file():
                        continue
                    plan, _ = _plan_for_entry(raw_mask_path, entry, max_crop_loss)
                    if not plan.has_remaining_artifacts:
                        continue
                    image = open_on_white(image_path)
                    if plan.crop_box is not None:
                        x1, y1, _, _ = plan.crop_box
                        inpainted_crop = inpaint_masked_regions(
                            lama_session, image.crop(plan.crop_box), plan.remaining_mask,
                        )
                        cleaned = image.convert("RGB").copy()
                        cleaned.paste(inpainted_crop, (x1, y1))
                    else:
                        cleaned = inpaint_masked_regions(lama_session, image, plan.remaining_mask)
                    clean_file = f"{record.key}.webp"
                    _save_clean_webp(cleaned, clean_dir / clean_file)
                    cache.of_image[record.key] = {
                        **entry,
                        "clean_file": clean_file,
                        "clean_crop_box": list(plan.crop_box) if plan.crop_box is not None else None,
                    }
                    inpaint_updated = True
                    done += 1
                    if done % CACHE_SAVE_INTERVAL == 0:
                        cache.save(dataset_dir)
                    on_inpaint_progress(done, len(pending_inpaint))
        finally:
            if inpaint_updated:
                cache.save(dataset_dir)


def _strip_logo_tags(record: Record) -> tuple[Record, set[str]]:
    removed: set[str] = set()
    updated_tags: dict[str, list[str]] = {}
    for category, tags in record.tags.items():
        kept = [tag for tag in tags if tag not in LOGO_ARTIFACT_TAGS]
        removed.update(tag for tag in tags if tag in LOGO_ARTIFACT_TAGS)
        if kept:
            updated_tags[category] = kept
    if not removed:
        return record, removed
    return replace(record, tags=updated_tags), removed


def _crop_tag(crop_box: CropBox) -> str:
    x1, y1, x2, y2 = crop_box
    return f"crop_{x1}_{y1}_{x2}_{y2}"


@dataclass(frozen=True)
class LogoCleanPass:
    mode: LogoCleanMode = LOGO_CLEAN_INPAINT_AND_MASK
    max_crop_loss: float = DEFAULT_LOGO_CLEAN_MAX_CROP_LOSS
    name: str = "logo_clean"

    def _compute_missing(self, state: DatasetState, runtime: PassRuntime) -> None:
        if runtime.cache_dir is None or self.mode == LOGO_CLEAN_OFF:
            return
        targets = list(state.crop_parent_records)
        if not targets:
            return
        cache = LogoCleanCache.load(state.dataset_dir)
        needs_work = any(
            _needs_detection(cache, state.dataset_dir, record)
            or _needs_subject_detection(cache, state.dataset_dir, record, self.max_crop_loss)
            or _needs_inpaint(cache, state.dataset_dir, record, self.mode, self.max_crop_loss)
            for record in targets
        )
        if not needs_work:
            return
        try:
            _detect_and_clean_images(
                state.dataset_dir,
                targets,
                runtime.cache_dir,
                self.mode,
                self.max_crop_loss,
                runtime.progress_callback("logo-detect"),
                runtime.progress_callback("logo-subject"),
                runtime.progress_callback("logo-inpaint"),
                ensure_files=runtime.ensure_files,
            )
        except (LoralakeError, RequestError) as e:
            if runtime.on_warning is not None:
                runtime.on_warning(f"logo clean skipped: {e}")

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        if self.mode == LOGO_CLEAN_OFF:
            return state
        if runtime.compute_missing:
            self._compute_missing(state, runtime)

        cache = LogoCleanCache.load(state.dataset_dir)
        target_keys = {record.key for record in state.crop_parent_records}
        mask_paths = dict(state.mask_paths)
        logo_mask_paths = dict(state.logo_mask_paths)
        cleaned_image_paths = dict(state.cleaned_image_paths)
        removed_by_key = {key: set(tags) for key, tags in state.removed_tags_by_key.items()}
        masks_dir = state.dataset_dir / RAW_LOGO_MASKS_DIR
        updated_records: list[Record] = []

        for record in state.records:
            if record.key not in target_keys:
                updated_records.append(record)
                continue
            image_path = state.dataset_dir / record.file
            entry = cache.of(record.key, image_path)
            raw_logo_mask = cache.raw_mask_path(state.dataset_dir, record.key, image_path)
            if entry is None or raw_logo_mask is None:
                updated_records.append(record)
                continue

            crop_box, has_remaining, orig_size = _cached_plan_summary(raw_logo_mask, entry, self.max_crop_loss)
            base_mask = mask_paths.get(record.key)

            if crop_box is not None:
                x1, y1, x2, y2 = crop_box
                record = replace(record, width=x2 - x1, height=y2 - y1, crop_box=crop_box)
                tag = _crop_tag(crop_box)
                if has_remaining:
                    logo_mask_paths[record.key] = raw_logo_mask
                    suffix = f".{tag}.loss_{base_mask.parent.name}.png" if base_mask is not None else f".{tag}.loss.png"
                    loss_mask_target = masks_dir / f"{record.key}{suffix}"
                    mask_paths[record.key] = build_logo_loss_mask(
                        raw_logo_mask, loss_mask_target, base_mask_path=base_mask, crop_box=crop_box,
                    )
                    if self.mode == LOGO_CLEAN_INPAINT_AND_MASK:
                        clean_path = cache.clean_image_path(
                            state.dataset_dir, record.key, image_path, expected_crop_box=crop_box,
                        )
                        if clean_path is not None:
                            cleaned_image_paths[record.key] = clean_path
                elif base_mask is not None and base_mask.is_file():
                    cropped_base = _crop_base_mask_if_active(
                        base_mask,
                        crop_box,
                        orig_size,
                        masks_dir / f"{record.key}.{tag}.{base_mask.parent.name}.png",
                    )
                    if cropped_base is not None:
                        mask_paths[record.key] = cropped_base
                    else:
                        mask_paths.pop(record.key, None)
            else:
                logo_mask_paths[record.key] = raw_logo_mask
                suffix = f".loss_{base_mask.parent.name}.png" if base_mask is not None else ".loss.png"
                loss_mask_target = masks_dir / f"{record.key}{suffix}"
                mask_paths[record.key] = build_logo_loss_mask(raw_logo_mask, loss_mask_target, base_mask_path=base_mask)
                if self.mode == LOGO_CLEAN_INPAINT_AND_MASK:
                    clean_path = cache.clean_image_path(
                        state.dataset_dir, record.key, image_path, expected_crop_box=None,
                    )
                    if clean_path is not None:
                        cleaned_image_paths[record.key] = clean_path

            stripped_record, removed_tags = _strip_logo_tags(record)
            removed_by_key.setdefault(record.key, set()).update(removed_tags | LOGO_ARTIFACT_TAGS)
            updated_records.append(stripped_record)

        dedup_updated = state.dedup
        if dedup_updated is not None:
            by_key = {record.key: record for record in updated_records}
            dedup_updated = replace(
                dedup_updated,
                records=[by_key[record.key] for record in dedup_updated.records if record.key in by_key],
            )

        return replace(
            state,
            records=tuple(updated_records),
            dedup=dedup_updated,
            mask_paths=mask_paths,
            logo_mask_paths=logo_mask_paths,
            cleaned_image_paths=cleaned_image_paths,
            removed_tags_by_key={key: frozenset(tags) for key, tags in removed_by_key.items() if tags},
        )
