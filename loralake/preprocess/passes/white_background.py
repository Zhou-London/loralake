import json
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, TypedDict

import numpy as np
import numpy.typing as npt
from PIL import Image, ImageFilter

from ...core.dataset import Record
from ...core.errors import LoralakeError
from ...core.files import replaced_atomically, write_text_atomically
from ...core.images import (
    file_has_transparent_background,
    file_has_white_border,
    near_white_pixel_mask,
    to_rgb_or_rgba,
)
from ...core.jsonio import parse_json
from ...core.net import Progress, RemoteFile, RequestError
from ..fingerprint import file_signature, open_on_white
from ..pipeline import Confidences, DatasetState, PassRuntime
from ..tags import TAGGER_CATEGORY, TRANSPARENT_BACKGROUND_TAG, WHITE_COMPOSITE_BACKGROUND_TAGS

REPO_AT_A_FIXED_COMMIT = ("https://huggingface.co/skytnt/anime-seg/resolve/"
                          "493cb60893f47441b26ec4fb9a306bce9e342982")
WEIGHTS_FILE = "model.safetensors"
MODEL_FILES = {
    WEIGHTS_FILE: RemoteFile(
        f"{REPO_AT_A_FIXED_COMMIT}/{WEIGHTS_FILE}",
        sha256="3351563ba8b61a01a66bacb79cf36aabce2da62d88b7606a719f573f23fe5d3e",
    ),
}
CACHE_FILE = ".white_bg_cache.json"
CACHE_VERSION = 2
RAW_MASKS_DIR = ".white_bg_masks"
RAW_MASK_MAX_SIDE = 512
DEFAULT_WHITE_BG_LOSS_WEIGHT = 0.25
BACKGROUND_PROB_CEILING = 32
MIN_WHITE_BACKGROUND_SHARE = 0.15
MIN_BG_NEAR_WHITE_SHARE = 0.84
MAX_BG_DARK_OR_VIVID_SHARE = 0.05
BG_DARK_CHANNEL_CEILING = 180
BG_VIVID_SPREAD_FLOOR = 35
EDGE_DILATION_KERNEL = 9
EDGE_FEATHER_RADIUS = 4.0


class WhiteBackgroundError(LoralakeError):
    pass


class WhiteBackgroundEntry(TypedDict):
    sig: str
    is_white_background: bool
    mask_file: str | None


class WhiteBackgroundCacheJson(TypedDict):
    version: int
    images: dict[str, WhiteBackgroundEntry]


def model_dir(cache_dir: Path) -> Path:
    return cache_dir / "anime_seg"


def model_files_to_download(cache_dir: Path) -> dict[Path, RemoteFile]:
    return {file: remote for name, remote in MODEL_FILES.items() if not (file := model_dir(cache_dir) / name).exists()}


def mask_dir_name_for_weight(loss_weight: float) -> str:
    return f".masks_w{int(round(loss_weight * 100)):03d}"


def _compact_size(width: int, height: int, max_side: int = RAW_MASK_MAX_SIDE) -> tuple[int, int]:
    longest = max(width, height)
    if longest <= max_side:
        return width, height
    scale = max_side / longest
    return max(1, round(width * scale)), max(1, round(height * scale))


def _save_mask_png(mask: Image.Image, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with replaced_atomically(target) as partial:
        mask.save(partial, "PNG")


def _extract_alpha_mask(image_path: Path, target: Path) -> None:
    with Image.open(image_path) as raw:
        rgba = to_rgb_or_rgba(raw, allow_alpha=True).convert("RGBA")
        alpha = rgba.getchannel("A")
        compact = alpha.resize(_compact_size(*alpha.size), Image.Resampling.BILINEAR)
    _save_mask_png(compact, target)


def _background_is_pure_white(image_path: Path, fg_mask: npt.NDArray[np.uint8]) -> bool:
    background = fg_mask < BACKGROUND_PROB_CEILING
    total = int(fg_mask.size)
    background_pixels = int(background.sum())
    if total <= 0 or background_pixels / total < MIN_WHITE_BACKGROUND_SHARE:
        return False
    rgb_image = open_on_white(image_path).resize((fg_mask.shape[1], fg_mask.shape[0]), Image.Resampling.BILINEAR)
    rgb = np.asarray(rgb_image, dtype=np.uint8)
    near_white = near_white_pixel_mask(rgb)
    if float(near_white[background].sum()) / background_pixels < MIN_BG_NEAR_WHITE_SHARE:
        return False
    channel_max = rgb.max(axis=-1)
    channel_spread = channel_max - rgb.min(axis=-1)
    dark_or_vivid = (channel_max < BG_DARK_CHANNEL_CEILING) | (channel_spread > BG_VIVID_SPREAD_FLOOR)
    return float(dark_or_vivid[background].sum()) / background_pixels <= MAX_BG_DARK_OR_VIVID_SHARE


def build_soft_loss_mask(raw_mask_path: Path, target_path: Path, loss_weight: float) -> Path:
    raw_mtime = raw_mask_path.stat().st_mtime_ns
    if target_path.is_file() and target_path.stat().st_mtime_ns >= raw_mtime:
        return target_path
    with Image.open(raw_mask_path) as raw:
        fg = raw.convert("L")
        dilated = fg.filter(ImageFilter.MaxFilter(EDGE_DILATION_KERNEL))
        feathered = dilated.filter(ImageFilter.GaussianBlur(EDGE_FEATHER_RADIUS))
        fg_array = np.asarray(feathered, dtype=np.float32) / 255.0
    soft = np.clip(loss_weight + (1.0 - loss_weight) * fg_array, loss_weight, 1.0)
    soft_uint8 = np.rint(soft * 255.0).astype(np.uint8)
    _save_mask_png(Image.fromarray(soft_uint8, mode="L"), target_path)
    return target_path


@dataclass
class WhiteBackgroundCache:
    of_image: dict[str, WhiteBackgroundEntry] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        try:
            saved = parse_json((dataset_dir / CACHE_FILE).read_text(encoding="utf-8"), WhiteBackgroundCacheJson)
            if saved["version"] == CACHE_VERSION:
                return cls(saved["images"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return cls()

    def save(self, dataset_dir: Path) -> None:
        saved: WhiteBackgroundCacheJson = {"version": CACHE_VERSION, "images": self.of_image}
        write_text_atomically(
            dataset_dir / CACHE_FILE,
            json.dumps(saved, ensure_ascii=False, separators=(",", ":")),
        )

    def of(self, key: str, image: Path) -> WhiteBackgroundEntry | None:
        entry = self.of_image.get(key)
        return entry if entry and entry["sig"] == file_signature(image) else None

    def is_detected_white_background(self, dataset_dir: Path, key: str, image: Path) -> bool:
        entry = self.of(key, image)
        return bool(entry and entry["is_white_background"])

    def raw_mask_path(self, dataset_dir: Path, key: str, image: Path) -> Path | None:
        entry = self.of(key, image)
        if not entry or not entry["is_white_background"] or not entry["mask_file"]:
            return None
        path = dataset_dir / RAW_MASKS_DIR / entry["mask_file"]
        return path if path.is_file() else None


def _is_segmentation_candidate(record: Record, image_path: Path) -> bool:
    if any(tag in record.all_tags for tag in WHITE_COMPOSITE_BACKGROUND_TAGS):
        return True
    return file_has_white_border(image_path)


def images_needing_segmentation(dataset_dir: Path, records: Collection[Record]) -> list[Record]:
    cache = WhiteBackgroundCache.load(dataset_dir)
    pending: list[Record] = []
    for record in records:
        image_path = dataset_dir / record.file
        if cache.of(record.key, image_path) is not None:
            continue
        if file_has_transparent_background(image_path):
            continue
        if _is_segmentation_candidate(record, image_path):
            pending.append(record)
    return pending


def detect_new_white_backgrounds(
    dataset_dir: Path,
    records: Collection[Record],
    cache_dir: Path,
    on_progress: Progress,
) -> None:
    cache = WhiteBackgroundCache.load(dataset_dir)
    masks_dir = dataset_dir / RAW_MASKS_DIR
    updated = False
    to_segment: list[Record] = []

    for record in records:
        image_path = dataset_dir / record.file
        if cache.of(record.key, image_path) is not None:
            continue
        sig = file_signature(image_path)
        if file_has_transparent_background(image_path):
            mask_name = f"{record.key}.png"
            _extract_alpha_mask(image_path, masks_dir / mask_name)
            cache.of_image[record.key] = {"sig": sig, "is_white_background": True, "mask_file": mask_name}
            updated = True
        elif _is_segmentation_candidate(record, image_path):
            to_segment.append(record)
        else:
            cache.of_image[record.key] = {"sig": sig, "is_white_background": False, "mask_file": None}
            updated = True

    if not to_segment:
        if updated:
            cache.save(dataset_dir)
        return

    try:
        from . import white_background_model
    except ImportError as e:
        if updated:
            cache.save(dataset_dir)
        raise WhiteBackgroundError("white-bg segmentation requires PyTorch and safetensors",
                                   hint="run inside the training environment") from e

    segmented = 0
    try:
        paths = [dataset_dir / record.file for record in to_segment]
        for batch in white_background_model.foreground_masks(paths, model_dir(cache_dir) / WEIGHTS_FILE):
            for record, fg_mask in zip(to_segment[segmented:segmented + len(batch)], batch):
                image_path = dataset_dir / record.file
                sig = file_signature(image_path)
                if _background_is_pure_white(image_path, fg_mask):
                    mask_name = f"{record.key}.png"
                    _save_mask_png(Image.fromarray(fg_mask, mode="L"), masks_dir / mask_name)
                    cache.of_image[record.key] = {"sig": sig, "is_white_background": True, "mask_file": mask_name}
                else:
                    cache.of_image[record.key] = {"sig": sig, "is_white_background": False, "mask_file": None}
            segmented += len(batch)
            updated = True
            on_progress(segmented, len(to_segment))
    except white_background_model.OutOfMemoryError as e:
        raise WhiteBackgroundError("out of VRAM during white-bg segmentation",
                                   hint="re-run once VRAM is free; already processed images are cached") from e
    finally:
        if updated:
            cache.save(dataset_dir)


def white_background_suggestions(record: Record, has_white_background: bool) -> Confidences:
    present = record.all_tags
    if not (has_white_background or TRANSPARENT_BACKGROUND_TAG in present):
        return {}
    has_other_background = any(
        tag.endswith("_background") and tag not in (*WHITE_COMPOSITE_BACKGROUND_TAGS, TRANSPARENT_BACKGROUND_TAG)
        for tag in present
    )
    if has_other_background:
        return {}
    return {tag: 1.0 for tag in WHITE_COMPOSITE_BACKGROUND_TAGS if tag not in present}


def reconcile_white_background_tags(
    general_tags: Collection[str],
    raw_general_tags: Collection[str],
    blocked_tags: Collection[str],
    has_transparent_background: bool = False,
) -> tuple[str, ...]:
    if not (has_transparent_background or TRANSPARENT_BACKGROUND_TAG in raw_general_tags):
        return tuple(general_tags)
    cleaned = [tag for tag in general_tags if tag != TRANSPARENT_BACKGROUND_TAG]
    has_other_background = any(
        tag.endswith("_background") and tag not in WHITE_COMPOSITE_BACKGROUND_TAGS
        for tag in cleaned
    )
    if not has_other_background:
        for background_tag in WHITE_COMPOSITE_BACKGROUND_TAGS:
            if background_tag not in blocked_tags and background_tag not in cleaned:
                cleaned.append(background_tag)
    return tuple(cleaned)


def ensure_white_background_mask(
    dataset_dir: Path,
    record: Record,
    cache_dir: Path | None,
    loss_weight: float,
    *,
    ensure_files: Callable[[str, dict[Path, RemoteFile]], None] | None = None,
) -> Path | None:
    if not (0.0 < loss_weight < 1.0):
        return None
    image_path = dataset_dir / record.file
    if not image_path.is_file():
        return None
    masks_dir = dataset_dir / RAW_MASKS_DIR
    raw_mask = masks_dir / f"{record.key}.png"
    weight_tag = int(round(loss_weight * 100))
    soft_path = masks_dir / f"{record.key}.w{weight_tag:03d}.png"
    if raw_mask.is_file() and raw_mask.stat().st_mtime_ns >= image_path.stat().st_mtime_ns:
        return build_soft_loss_mask(raw_mask, soft_path, loss_weight)
    if file_has_transparent_background(image_path):
        _extract_alpha_mask(image_path, raw_mask)
        return build_soft_loss_mask(raw_mask, soft_path, loss_weight)
    if cache_dir is None:
        return None
    try:
        if (to_download := model_files_to_download(cache_dir)) and ensure_files is not None:
            ensure_files("anime-seg model", to_download)
        from . import white_background_model
    except (ImportError, LoralakeError, RequestError):
        return None
    weights = model_dir(cache_dir) / WEIGHTS_FILE
    if not weights.is_file():
        return None
    try:
        for batch in white_background_model.foreground_masks([image_path], weights):
            if batch:
                _save_mask_png(Image.fromarray(batch[0], mode="L"), raw_mask)
                return build_soft_loss_mask(raw_mask, soft_path, loss_weight)
    except (LoralakeError, RuntimeError):
        return None
    return None


@dataclass(frozen=True)
class WhiteBackgroundPass:
    loss_weight: float = DEFAULT_WHITE_BG_LOSS_WEIGHT
    name: str = "white_background"

    def _compute_missing(self, state: DatasetState, runtime: PassRuntime) -> None:
        if runtime.cache_dir is None:
            return
        needs_model = bool(images_needing_segmentation(state.dataset_dir, state.records))
        try:
            if needs_model and (to_download := model_files_to_download(runtime.cache_dir)) and runtime.ensure_files is not None:
                runtime.ensure_files("anime-seg model", to_download)
            detect_new_white_backgrounds(
                state.dataset_dir, state.records, runtime.cache_dir, runtime.progress_callback("white-bg"),
            )
        except (LoralakeError, RequestError) as e:
            if runtime.on_warning is not None:
                runtime.on_warning(f"white-bg segmentation skipped ({e}); using alpha channel only")

    def _soft_mask_for(self, dataset_dir: Path, key: str, image_path: Path,
                       cache: WhiteBackgroundCache, has_transparent_background: bool) -> Path | None:
        if not (0.0 < self.loss_weight < 1.0):
            return None
        raw_mask = cache.raw_mask_path(dataset_dir, key, image_path)
        if raw_mask is None and has_transparent_background:
            raw_mask = dataset_dir / RAW_MASKS_DIR / f"{key}.png"
            if not raw_mask.is_file() or raw_mask.stat().st_mtime_ns < image_path.stat().st_mtime_ns:
                _extract_alpha_mask(image_path, raw_mask)
        if raw_mask is None:
            return None
        weight_tag = int(round(self.loss_weight * 100))
        soft_path = dataset_dir / RAW_MASKS_DIR / f"{key}.w{weight_tag:03d}.png"
        return build_soft_loss_mask(raw_mask, soft_path, self.loss_weight)

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        if runtime.compute_missing:
            self._compute_missing(state, runtime)
        cache = WhiteBackgroundCache.load(state.dataset_dir)
        merged_suggestions = {key: dict(tags) for key, tags in state.suggested_tags.items()}
        detected_keys = set(state.detected_white_bg_keys)
        transparent_keys = set(state.transparent_background_keys)
        detected_masks: dict[str, Path] = dict(state.detected_mask_paths)
        mask_paths: dict[str, Path] = dict(state.mask_paths)
        updated_records: list[Record] = []

        for raw_record, record in zip(state.raw_records, state.records):
            image_path = state.dataset_dir / record.file
            has_transparent_background = file_has_transparent_background(image_path)
            if has_transparent_background:
                transparent_keys.add(record.key)
            is_detected = cache.is_detected_white_background(state.dataset_dir, record.key, image_path)
            is_white_bg = has_transparent_background or is_detected
            if is_white_bg:
                detected_keys.add(record.key)
                if (soft_mask := self._soft_mask_for(
                        state.dataset_dir, record.key, image_path, cache, has_transparent_background)) is not None:
                    detected_masks[record.key] = soft_mask
                    mask_paths[record.key] = soft_mask

            suggestions = white_background_suggestions(raw_record, is_white_bg)
            if not suggestions:
                updated_records.append(record)
                continue
            existing = merged_suggestions.get(record.key, {})
            merged_suggestions[record.key] = {
                **existing,
                **{tag: conf for tag, conf in suggestions.items() if tag not in existing},
            }
            if not state.options.add_missing_tags:
                updated_records.append(record)
                continue
            current_tagger = list(record.tags.get(TAGGER_CATEGORY, ()))
            already_present = record.all_tags
            added = [tag for tag in suggestions if tag not in already_present]
            if added:
                updated = replace(record, tags={**record.tags, TAGGER_CATEGORY: [*current_tagger, *added]})
                updated_records.append(updated)
            else:
                updated_records.append(record)

        return replace(
            state,
            records=tuple(updated_records),
            suggested_tags=merged_suggestions,
            detected_white_bg_keys=frozenset(detected_keys),
            transparent_background_keys=frozenset(transparent_keys),
            detected_mask_paths=detected_masks,
            mask_paths=mask_paths,
        )
