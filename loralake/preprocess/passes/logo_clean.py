import json
from collections.abc import Collection
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, TypedDict

import numpy as np
from PIL import Image, ImageFilter
from scipy import ndimage

from ...core.dataset import Record
from ...core.errors import LoralakeError
from ...core.files import replaced_atomically, write_text_atomically
from ...core.images import WEBP_METHOD, to_rgb_or_rgba
from ...core.jsonio import parse_json
from ...core.net import Progress, RemoteFile, RequestError
from ..fingerprint import file_signature, open_on_white
from ..pipeline import DatasetState, PassRuntime
from ..state import LOGO_CLEAN_INPAINT_AND_MASK, LOGO_CLEAN_OFF, LogoCleanMode
from .lama_model import LAMA_MANGA_MODEL, inpaint_masked_regions, lama_model_path
from .onnx_detectors import (
    OCR_DET_MODEL,
    WATERMARK_YOLO_MODEL,
    MaskArray,
    detect_edge_text_mask,
    detect_edge_watermark_mask,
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


class LogoCleanCacheJson(TypedDict):
    version: int
    images: dict[str, LogoCleanEntry]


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


def model_files_to_download(cache_dir: Path, mode: LogoCleanMode) -> dict[Path, RemoteFile]:
    if mode == LOGO_CLEAN_OFF:
        return {}
    required: dict[Path, RemoteFile] = {
        ocr_det_model_path(cache_dir): OCR_DET_MODEL,
        watermark_yolo_model_path(cache_dir): WATERMARK_YOLO_MODEL,
    }
    if mode == LOGO_CLEAN_INPAINT_AND_MASK:
        required[lama_model_path(cache_dir)] = LAMA_MANGA_MODEL
    return {path: remote for path, remote in required.items() if not path.exists()}


def build_logo_loss_mask(raw_logo_mask_path: Path, target_path: Path, *, base_mask_path: Path | None = None) -> Path:
    newest_src_mtime = raw_logo_mask_path.stat().st_mtime_ns
    if base_mask_path is not None and base_mask_path.is_file():
        newest_src_mtime = max(newest_src_mtime, base_mask_path.stat().st_mtime_ns)
    if target_path.is_file() and target_path.stat().st_mtime_ns >= newest_src_mtime:
        return target_path

    with Image.open(raw_logo_mask_path) as raw_logo:
        logo_arr = np.asarray(raw_logo.convert("L"), dtype=np.uint8)
        dilated_arr = np.asarray(ndimage.maximum_filter(logo_arr, size=LOSS_MASK_DILATION_KERNEL), dtype=np.uint8)
        feathered = Image.fromarray(dilated_arr, mode="L").filter(ImageFilter.GaussianBlur(LOSS_MASK_FEATHER_RADIUS))
        logo_weight = 1.0 - (np.asarray(feathered, dtype=np.float32) / 255.0)

    if base_mask_path is not None and base_mask_path.is_file():
        with Image.open(base_mask_path) as raw_base:
            base_l = raw_base.convert("L")
            if base_l.size != (logo_weight.shape[1], logo_weight.shape[0]):
                base_l = base_l.resize((logo_weight.shape[1], logo_weight.shape[0]), Image.Resampling.BILINEAR)
            base_weight = np.asarray(base_l, dtype=np.float32) / 255.0
        combined = np.clip(base_weight * logo_weight, 0.0, 1.0)
    else:
        combined = np.clip(logo_weight, 0.0, 1.0)

    mask_uint8 = np.rint(combined * 255.0).astype(np.uint8)
    _save_mask_png(Image.fromarray(mask_uint8, mode="L"), target_path)
    return target_path


@dataclass
class LogoCleanCache:
    of_image: dict[str, LogoCleanEntry] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        try:
            saved = parse_json((dataset_dir / CACHE_FILE).read_text(encoding="utf-8"), LogoCleanCacheJson)
            if saved["version"] == CACHE_VERSION:
                return cls(saved["images"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return cls()

    def save(self, dataset_dir: Path) -> None:
        saved: LogoCleanCacheJson = {"version": CACHE_VERSION, "images": self.of_image}
        write_text_atomically(
            dataset_dir / CACHE_FILE,
            json.dumps(saved, ensure_ascii=False, separators=(",", ":")),
        )

    def of(self, key: str, image_path: Path) -> LogoCleanEntry | None:
        entry = self.of_image.get(key)
        return entry if entry and entry["sig"] == file_signature(image_path) else None

    def raw_mask_path(self, dataset_dir: Path, key: str, image_path: Path) -> Path | None:
        entry = self.of(key, image_path)
        if not entry or not entry["has_logo"] or not entry["mask_file"]:
            return None
        path = dataset_dir / RAW_LOGO_MASKS_DIR / entry["mask_file"]
        return path if path.is_file() else None

    def clean_image_path(self, dataset_dir: Path, key: str, image_path: Path) -> Path | None:
        entry = self.of(key, image_path)
        if not entry or not entry["has_logo"] or not entry["clean_file"]:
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


def _needs_inpaint(cache: LogoCleanCache, dataset_dir: Path, record: Record, mode: LogoCleanMode) -> bool:
    if mode != LOGO_CLEAN_INPAINT_AND_MASK:
        return False
    image_path = dataset_dir / record.file
    entry = cache.of(record.key, image_path)
    if entry is None or not entry["has_logo"]:
        return False
    return entry["clean_file"] is None or not (dataset_dir / CLEAN_IMAGES_DIR / entry["clean_file"]).is_file()


def _detect_and_clean_images(
    dataset_dir: Path,
    records: Collection[Record],
    cache_dir: Path,
    mode: LogoCleanMode,
    on_detect_progress: Progress,
    on_inpaint_progress: Progress,
) -> None:
    cache = LogoCleanCache.load(dataset_dir)
    pending_detect = [record for record in records if _needs_detection(cache, dataset_dir, record)]
    masks_dir = dataset_dir / RAW_LOGO_MASKS_DIR
    clean_dir = dataset_dir / CLEAN_IMAGES_DIR
    updated = False

    if pending_detect:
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

    pending_inpaint = [record for record in records if _needs_inpaint(cache, dataset_dir, record, mode)]
    if pending_inpaint:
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
                    image = open_on_white(image_path)
                    with Image.open(raw_mask_path) as mask_img:
                        binary_mask = np.asarray(mask_img.convert("L"), dtype=np.uint8)
                    cleaned = inpaint_masked_regions(lama_session, image, binary_mask)
                    clean_file = f"{record.key}.webp"
                    _save_clean_webp(cleaned, clean_dir / clean_file)
                    cache.of_image[record.key] = {**entry, "clean_file": clean_file}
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


@dataclass(frozen=True)
class LogoCleanPass:
    mode: LogoCleanMode = LOGO_CLEAN_INPAINT_AND_MASK
    name: str = "logo_clean"

    def _compute_missing(self, state: DatasetState, runtime: PassRuntime) -> None:
        if runtime.cache_dir is None or self.mode == LOGO_CLEAN_OFF:
            return
        targets = [record for record in state.kept_records if not record.is_crop]
        if not targets:
            return
        cache = LogoCleanCache.load(state.dataset_dir)
        needs_work = any(
            _needs_detection(cache, state.dataset_dir, record)
            or _needs_inpaint(cache, state.dataset_dir, record, self.mode)
            for record in targets
        )
        if not needs_work:
            return
        try:
            if (to_download := model_files_to_download(runtime.cache_dir, self.mode)) and runtime.ensure_files is not None:
                runtime.ensure_files("logo clean model", to_download)
            _detect_and_clean_images(
                state.dataset_dir,
                targets,
                runtime.cache_dir,
                self.mode,
                runtime.progress_callback("logo-detect"),
                runtime.progress_callback("logo-inpaint"),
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
        kept_keys = {record.key for record in state.kept_records if not record.is_crop}
        mask_paths = dict(state.mask_paths)
        logo_mask_paths = dict(state.logo_mask_paths)
        cleaned_image_paths = dict(state.cleaned_image_paths)
        removed_by_key = {key: set(tags) for key, tags in state.removed_tags_by_key.items()}
        masks_dir = state.dataset_dir / RAW_LOGO_MASKS_DIR
        updated_records: list[Record] = []

        for record in state.records:
            if record.key not in kept_keys:
                updated_records.append(record)
                continue
            image_path = state.dataset_dir / record.file
            raw_logo_mask = cache.raw_mask_path(state.dataset_dir, record.key, image_path)
            if raw_logo_mask is None:
                updated_records.append(record)
                continue

            logo_mask_paths[record.key] = raw_logo_mask
            base_mask = mask_paths.get(record.key)
            suffix = f".loss_{base_mask.parent.name}.png" if base_mask is not None else ".loss.png"
            loss_mask_target = masks_dir / f"{record.key}{suffix}"
            mask_paths[record.key] = build_logo_loss_mask(raw_logo_mask, loss_mask_target, base_mask_path=base_mask)

            if self.mode == LOGO_CLEAN_INPAINT_AND_MASK:
                clean_path = cache.clean_image_path(state.dataset_dir, record.key, image_path)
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
