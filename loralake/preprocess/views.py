import json
import os
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from ..core.dataset import RECORD_KEY_PATTERN, Record
from ..core.files import replaced_atomically, write_text_atomically
from ..core.images import WEBP_METHOD, file_needs_exif_transpose, to_rgb_or_rgba

CAPTION_SUFFIX = ".txt"
PREFIXES_FILE = ".caption_prefixes.json"
FILE_OF_A_RECORD = re.compile(rf"^({RECORD_KEY_PATTERN})[._]")
WEBP_QUALITY = 95
JPEG_QUALITY = 95


@dataclass
class ViewSummary:
    path: Path
    images: int = 0
    linked: int = 0
    copied: int = 0
    captions_written: int = 0
    removed: int = 0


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


def _write_transposed_copy(src: Path, dst: Path) -> None:
    src_stat = src.stat()
    with Image.open(src) as raw, replaced_atomically(dst) as partial:
        save_format = _save_format_for(raw, dst)
        converted = to_rgb_or_rgba(raw, allow_alpha=save_format != "JPEG")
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


def materialize_view(dataset_dir: Path, records: Iterable[Record], view_dir: Path,
                     caption: Callable[[Record], str],
                     prefix_count: Callable[[Record], int] | None = None) -> ViewSummary:
    view_dir.mkdir(parents=True, exist_ok=True)
    summary = ViewSummary(view_dir)
    expected_stems: set[str] = set()
    prefixes: dict[str, int] = {}
    for record in records:
        source = dataset_dir / record.file
        image = view_dir / record.file
        expected_stems.add(image.stem)
        transposed = file_needs_exif_transpose(source)
        if not _is_up_to_date(source, image, transposed):
            image.unlink(missing_ok=True)
            if transposed:
                _write_transposed_copy(source, image)
                summary.copied += 1
            elif _try_hard_link(source, image):
                summary.linked += 1
            else:
                shutil.copy2(source, image)
                summary.copied += 1
        text = caption(record)
        summary.captions_written += _write_if_changed(image.with_suffix(CAPTION_SUFFIX), text)
        if prefix_count is not None and (keep := prefix_count(record)) > 0:
            prefixes[text] = keep
        summary.images += 1
    if prefix_count is not None:
        _write_if_changed(view_dir / PREFIXES_FILE, json.dumps(prefixes, ensure_ascii=False, separators=(",", ":")))
    for file in view_dir.iterdir():
        key = _record_key_of(file)
        if file.is_file() and key is not None and key not in expected_stems:
            file.unlink()
            summary.removed += 1
    return summary
