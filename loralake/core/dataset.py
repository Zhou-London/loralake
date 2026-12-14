import json
import re
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal, Required, Self, TypedDict

from .errors import LoralakeError
from .jsonio import parse_json

METADATA_FILE = "metadata.jsonl"
TAG_CATEGORIES = ("artist", "copyright", "character", "general", "meta")
RECORD_KEY_PATTERN = r"[a-z0-9]+_\d+(?:_c\d+)?"
CROP_RECORD_KEY_PATTERN = re.compile(r"^[a-z0-9]+_\d+_c\d+$")

type TagsByCategory = dict[str, list[str]]
type DownloadSource = Literal["mirror", "cdn"]
type CropBox = tuple[int, int, int, int]


class DatasetNotFoundError(LoralakeError):
    pass


class RecordJson(TypedDict, total=False):
    site: str
    source: str
    id: Required[int]
    md5: str
    file_url: str
    file_ext: str
    width: int
    height: int
    rating: str
    score: int
    tags: TagsByCategory
    file_size: int | None
    source_url: str
    created_at: str
    file: str
    via: DownloadSource
    parent_id: int | None


def dataset_name(tags: str) -> str:
    return re.sub(r'[<>:"/\\|?*\s]+', "_", tags).strip(" ._") or "dataset"


def record_key(site: str, post_id: int) -> str:
    return f"{site}_{post_id}"


def crop_record_key(site: str, post_id: int, crop_index: int) -> str:
    return f"{record_key(site, post_id)}_c{crop_index}"


def is_crop_key(key: str) -> bool:
    return bool(CROP_RECORD_KEY_PATTERN.match(key))


def flatten_tags(tags: TagsByCategory) -> set[str]:
    return {tag for names in tags.values() for tag in names}


@dataclass(frozen=True)
class Record:
    site: str
    id: int
    file: str
    rating: str = ""
    created_at: str = ""
    width: int = 0
    height: int = 0
    tags: TagsByCategory = field(default_factory=dict)
    parent_id: int | None = None
    parent_is_recorded: bool = False
    crop_index: int | None = None
    crop_box: CropBox | None = None
    parent_key: str | None = None

    @property
    def key(self) -> str:
        if self.crop_index is not None:
            return crop_record_key(self.site, self.id, self.crop_index)
        return record_key(self.site, self.id)

    @property
    def is_crop(self) -> bool:
        return self.crop_index is not None

    @property
    def year(self) -> int | None:
        return int(self.created_at[:4]) if self.created_at[:4].isdigit() else None

    @property
    def all_tags(self) -> set[str]:
        return flatten_tags(self.tags)

    @classmethod
    def from_json(cls, data: RecordJson) -> Self:
        site_under_legacy_key = data.get("source")
        return cls(
            site=data.get("site") or site_under_legacy_key or "",
            id=int(data["id"]),
            file=data.get("file") or "",
            rating=data.get("rating") or "",
            created_at=data.get("created_at") or "",
            width=data.get("width") or 0,
            height=data.get("height") or 0,
            tags=data.get("tags") or {},
            parent_id=data.get("parent_id"),
            parent_is_recorded="parent_id" in data,
        )


def _read_parsed_lines(dataset_dir: Path) -> Iterator[tuple[RecordJson, Record]]:
    path = dataset_dir / METADATA_FILE
    if not path.exists():
        return
    with path.open(encoding="utf-8") as f:
        for line in f:
            try:
                data = parse_json(line, RecordJson)
                yield data, Record.from_json(data)
            except (ValueError, KeyError, TypeError, AttributeError):
                continue


def read_records(dataset_dir: Path) -> Iterator[Record]:
    for _, record in _read_parsed_lines(dataset_dir):
        yield record


def record_parents(dataset_dir: Path, parent_of: Mapping[str, int | None]) -> None:
    latest = {record.key: data for data, record in _read_parsed_lines(dataset_dir)}
    with (dataset_dir / METADATA_FILE).open("a", encoding="utf-8") as metadata:
        for key, parent_id in parent_of.items():
            if key in latest:
                updated: RecordJson = {**latest[key], "parent_id": parent_id}
                metadata.write(json.dumps(updated, ensure_ascii=False) + "\n")


def available_records(dataset_dir: Path) -> list[Record]:
    latest = {record.key: record for record in read_records(dataset_dir) if record.site and record.file}
    return [record for record in latest.values() if (dataset_dir / record.file).exists()]


def find_dataset(name_or_path: str, dataset_dir: Path) -> Path | None:
    candidates = [Path(name_or_path), dataset_dir / name_or_path, dataset_dir / dataset_name(name_or_path)]
    return next((path for path in candidates if (path / METADATA_FILE).exists()), None)


def require_dataset(name_or_path: str, dataset_dir: Path) -> Path:
    path = find_dataset(name_or_path, dataset_dir)
    if path is None:
        raise DatasetNotFoundError(f"dataset not found: {name_or_path} (missing {METADATA_FILE})")
    return path
