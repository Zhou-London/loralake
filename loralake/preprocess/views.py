import os
import re
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path

from ..core.dataset import RECORD_KEY_PATTERN, Record

CAPTION_SUFFIX = ".txt"
FILE_OF_A_RECORD = re.compile(rf"^({RECORD_KEY_PATTERN})[._]")


@dataclass
class ViewSummary:
    path: Path
    images: int = 0
    linked: int = 0
    copied: int = 0
    captions_written: int = 0
    removed: int = 0


def _is_same_file_or_same_size(src: Path, dst: Path) -> bool:
    try:
        return os.path.samefile(src, dst) or src.stat().st_size == dst.stat().st_size
    except OSError:
        return False


def _try_hard_link(src: Path, dst: Path) -> bool:
    try:
        os.link(src, dst)
        return True
    except OSError:
        return False


def _write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


def _record_key_of(file: Path) -> str | None:
    match = FILE_OF_A_RECORD.match(file.name)
    return match.group(1) if match else None


def materialize_view(dataset_dir: Path, records: Iterable[Record], view_dir: Path,
                     caption: Callable[[Record], str]) -> ViewSummary:
    view_dir.mkdir(parents=True, exist_ok=True)
    summary = ViewSummary(view_dir)
    expected_stems: set[str] = set()
    for record in records:
        source = dataset_dir / record.file
        image = view_dir / record.file
        expected_stems.add(image.stem)
        if not _is_same_file_or_same_size(source, image):
            image.unlink(missing_ok=True)
            if _try_hard_link(source, image):
                summary.linked += 1
            else:
                shutil.copy2(source, image)
                summary.copied += 1
        summary.captions_written += _write_if_changed(image.with_suffix(CAPTION_SUFFIX), caption(record))
        summary.images += 1
    for file in view_dir.iterdir():
        key = _record_key_of(file)
        if file.is_file() and key is not None and key not in expected_stems:
            file.unlink()
            summary.removed += 1
    return summary
