from pathlib import Path

import pytest

from loralake.core.dataset import METADATA_FILE
from loralake.transfer.archive import (
    ArchiveError,
    archive_path,
    find_archive,
    pack_dataset,
    packed_dataset_name,
    unpack_dataset,
)


def _dataset(root: Path, name: str = "miku") -> Path:
    dataset_dir = root / name
    dataset_dir.mkdir(parents=True)
    (dataset_dir / METADATA_FILE).write_text('{"id": 1}\n', encoding="utf-8")
    (dataset_dir / "danbooru_1.webp").write_bytes(b"image")
    (dataset_dir / "danbooru_2.webp.part").write_bytes(b"half downloaded")
    return dataset_dir


def test_a_packed_dataset_unpacks_to_the_same_files_without_unfinished_downloads(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path / "here")
    archive = archive_path("miku", tmp_path / "here")
    packed = pack_dataset(dataset_dir, archive)
    assert (packed.file_count, packed.original_bytes) == (2, len('{"id": 1}\n') + len(b"image"))
    assert find_archive("miku", tmp_path / "here") == archive
    assert packed_dataset_name(archive) == "miku"

    unpacked = unpack_dataset(archive, "miku", tmp_path / "there")
    assert sorted(path.name for path in unpacked.iterdir()) == ["danbooru_1.webp", METADATA_FILE]
    assert (unpacked / "danbooru_1.webp").read_bytes() == b"image"
    assert list((tmp_path / "there").iterdir()) == [unpacked]


def test_unpacking_replaces_an_existing_dataset(tmp_path: Path) -> None:
    archive = archive_path("miku", tmp_path)
    pack_dataset(_dataset(tmp_path / "source"), archive)
    stale = _dataset(tmp_path / "target")
    (stale / "danbooru_9.webp").write_bytes(b"stale")
    unpacked = unpack_dataset(archive, "miku", tmp_path / "target")
    assert not (unpacked / "danbooru_9.webp").exists()


def test_a_file_that_is_not_an_archive_is_reported(tmp_path: Path) -> None:
    not_an_archive = tmp_path / "broken.tar.zst"
    not_an_archive.write_bytes(b"this is not zstd")
    with pytest.raises(ArchiveError):
        packed_dataset_name(not_an_archive)


def test_an_archive_without_metadata_is_not_a_dataset(tmp_path: Path) -> None:
    folder = tmp_path / "source" / "photos"
    folder.mkdir(parents=True)
    (folder / "a.webp").write_bytes(b"image")
    archive = archive_path("photos", tmp_path)
    pack_dataset(folder, archive)
    with pytest.raises(ArchiveError, match=METADATA_FILE):
        unpack_dataset(archive, "photos", tmp_path / "target")
    assert not (tmp_path / "target" / "photos").exists()
