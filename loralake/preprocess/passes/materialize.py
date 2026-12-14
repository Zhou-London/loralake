import json
import os
import re
import shutil
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from PIL import Image

from ...core.dataset import RECORD_KEY_PATTERN, CropBox, Record
from ...core.files import replaced_atomically, write_text_atomically
from ...core.images import WEBP_METHOD, file_needs_exif_transpose, image_size, open_image, to_rgb_or_rgba
from ..pipeline import DatasetState, PassRuntime, ViewSummary

CAPTION_SUFFIX = ".txt"
PREFIXES_FILE = ".caption_prefixes.json"
PROTECTED_FILE = ".caption_protected.json"
CROP_BOXES_FILE = ".crop_boxes.json"
MASKS_DIR = ".masks"
FILE_OF_A_RECORD = re.compile(rf"^({RECORD_KEY_PATTERN})[._]")
WEBP_QUALITY = 95
JPEG_QUALITY = 95


def _is_up_to_date(src: Path, dst: Path, transposed: bool) -> bool:
    try:
        if os.path.samefile(src, dst):
            return not transposed
        src_stat, dst_stat = src.stat(), dst.stat()
        if transposed:
            return dst_stat.st_mtime_ns == src_stat.st_mtime_ns
        return src_stat.st_size == dst_stat.st_size and src_stat.st_mtime_ns == dst_stat.st_mtime_ns
    except OSError:
        return False


def _try_hard_link(src: Path, dst: Path) -> bool:
    try:
        os.link(src, dst)
        return True
    except OSError:
        return False


def _save_format_for(raw: Image.Image, dst: Path) -> str:
    found = Image.registered_extensions().get(dst.suffix.lower())
    return found or raw.format or "PNG"


def _write_image_copy(src: Path, dst: Path, crop_box: CropBox | None = None) -> None:
    src_stat = src.stat()
    with open_image(src) as raw, replaced_atomically(dst) as partial:
        save_format = _save_format_for(raw, dst)
        converted = to_rgb_or_rgba(raw, allow_alpha=save_format != "JPEG")
        if crop_box is not None:
            converted = converted.crop(crop_box)
        if save_format == "WEBP":
            converted.save(partial, "WEBP", quality=WEBP_QUALITY, method=WEBP_METHOD)
        elif save_format == "JPEG":
            converted.save(partial, "JPEG", quality=JPEG_QUALITY, subsampling=0)
        else:
            converted.save(partial, save_format)
    os.utime(dst, ns=(src_stat.st_atime_ns, src_stat.st_mtime_ns))


def _write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    write_text_atomically(path, text)
    return True


def _record_key_of(file: Path) -> str | None:
    match = FILE_OF_A_RECORD.match(file.name)
    return match.group(1) if match else None


def _sync_mask_file(src: Path, dst: Path) -> None:
    if _is_up_to_date(src, dst, transposed=False):
        return
    dst.unlink(missing_ok=True)
    if not _try_hard_link(src, dst):
        shutil.copy2(src, dst)


def _load_crop_boxes(path: Path) -> dict[str, CropBox]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    boxes: dict[str, CropBox] = {}
    for key, value in raw.items():
        if isinstance(key, str) and isinstance(value, list) and len(value) == 4 and all(isinstance(v, int) for v in value):
            boxes[key] = (value[0], value[1], value[2], value[3])
    return boxes


def _is_crop_up_to_date(src: Path, dst: Path, crop_box: CropBox, previous_box: CropBox | None) -> bool:
    if previous_box != crop_box:
        return False
    try:
        src_stat, dst_stat = src.stat(), dst.stat()
        if dst_stat.st_mtime_ns != src_stat.st_mtime_ns:
            return False
        x1, y1, x2, y2 = crop_box
        return image_size(dst) == (x2 - x1, y2 - y1)
    except OSError:
        return False


def _view_file_for(view_dir: Path, record: Record, source: Path) -> Path:
    if record.is_crop:
        return view_dir / f"{record.key}{source.suffix}"
    original = Path(record.file)
    if source.suffix.lower() != original.suffix.lower():
        return view_dir / original.with_suffix(source.suffix).name
    return view_dir / record.file


def materialize_view(dataset_dir: Path, records: Iterable[Record], view_dir: Path,
                     caption: Callable[[Record], str],
                     prefix_count: Callable[[Record], int] | None = None,
                     protected_tags: Callable[[Record], Sequence[str]] | None = None,
                     mask_source: Callable[[Record], Path | None] | None = None,
                     masks_dir_name: str = MASKS_DIR,
                     image_source: Callable[[Record], Path | None] | None = None,
                     crop_box_of: Callable[[Record], CropBox | None] | None = None) -> ViewSummary:
    view_dir.mkdir(parents=True, exist_ok=True)
    summary = ViewSummary(view_dir)
    expected_files: set[str] = set()
    prefixes: dict[str, int] = {}
    protected_by_caption: dict[str, list[str]] = {}
    crop_boxes_file = view_dir / CROP_BOXES_FILE
    previous_crop_boxes = _load_crop_boxes(crop_boxes_file)
    active_crop_boxes: dict[str, list[int]] = {}
    expected_masks: set[str] = set()
    masks_dir = view_dir / masks_dir_name
    for record in records:
        source = (image_source(record) if image_source is not None else None) or (dataset_dir / record.file)
        image = _view_file_for(view_dir, record, source)
        caption_file = image.with_suffix(CAPTION_SUFFIX)
        expected_files.add(image.name)
        expected_files.add(caption_file.name)
        crop_box = crop_box_of(record) if crop_box_of is not None else record.crop_box
        if crop_box is not None:
            active_crop_boxes[record.key] = list(crop_box)
            if not _is_crop_up_to_date(source, image, crop_box, previous_crop_boxes.get(record.key)):
                image.unlink(missing_ok=True)
                _write_image_copy(source, image, crop_box)
                summary.copied += 1
        else:
            transposed = file_needs_exif_transpose(source)
            was_cropped = previous_crop_boxes.get(record.key) is not None
            if was_cropped or not _is_up_to_date(source, image, transposed):
                image.unlink(missing_ok=True)
                if transposed:
                    _write_image_copy(source, image)
                    summary.copied += 1
                elif _try_hard_link(source, image):
                    summary.linked += 1
                else:
                    shutil.copy2(source, image)
                    summary.copied += 1
        text = caption(record)
        summary.captions_written += _write_if_changed(caption_file, text)
        if prefix_count is not None and (keep := prefix_count(record)) > 0:
            prefixes[text] = keep
        if protected_tags is not None and (anchors := list(protected_tags(record))):
            protected_by_caption[text] = anchors
        if mask_source is not None and (mask_src := mask_source(record)) is not None and mask_src.is_file():
            masks_dir.mkdir(parents=True, exist_ok=True)
            mask_dst = masks_dir / f"{image.stem}{mask_src.suffix}"
            _sync_mask_file(mask_src, mask_dst)
            expected_masks.add(mask_dst.name)
        summary.images += 1
    if prefix_count is not None:
        _write_if_changed(view_dir / PREFIXES_FILE, json.dumps(prefixes, ensure_ascii=False, separators=(",", ":")))
    if protected_tags is not None:
        _write_if_changed(view_dir / PROTECTED_FILE,
                          json.dumps(protected_by_caption, ensure_ascii=False, separators=(",", ":")))
    if active_crop_boxes:
        _write_if_changed(crop_boxes_file, json.dumps(active_crop_boxes, ensure_ascii=False, separators=(",", ":")))
    else:
        crop_boxes_file.unlink(missing_ok=True)
    for file in view_dir.iterdir():
        key = _record_key_of(file)
        if file.is_file() and key is not None and file.name not in expected_files:
            file.unlink()
            summary.removed += 1
    for entry in view_dir.iterdir():
        if entry.is_dir() and entry.name.startswith(MASKS_DIR) and entry != masks_dir:
            shutil.rmtree(entry, ignore_errors=True)
    if masks_dir.is_dir():
        for file in masks_dir.iterdir():
            if file.is_file() and file.name not in expected_masks:
                file.unlink()
        if not expected_masks:
            masks_dir.rmdir()
    return summary


@dataclass(frozen=True)
class MaterializeViewPass:
    view_dir: Path
    masks_dir_name: str = MASKS_DIR
    name: str = "materialize_view"

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        del runtime
        kept = state.kept_records
        summary = materialize_view(
            state.dataset_dir,
            kept,
            self.view_dir,
            lambda record: state.compiled[record.key].caption_text,
            lambda record: state.compiled[record.key].prefix_count,
            lambda record: state.compiled[record.key].protected_tags,
            lambda record: state.compiled[record.key].mask_path,
            masks_dir_name=self.masks_dir_name,
            image_source=lambda record: state.compiled[record.key].source_path,
            crop_box_of=lambda record: state.compiled[record.key].crop_box,
        )
        return replace(state, view_summary=summary)
