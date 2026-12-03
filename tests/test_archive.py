import os
import sys
from pathlib import Path

import pytest

from loralake.core.dataset import METADATA_FILE
from loralake.preprocess.fingerprint import file_signature
from loralake.transfer.archive import (
    ArchiveError,
    archive_path,
    find_archive,
    pack_dataset,
    packed_dataset_name,
    unpack_dataset,
)

if sys.version_info >= (3, 14):
    import tarfile
else:
    from backports.zstd import tarfile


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


def test_caches_that_recognise_images_by_size_and_time_stay_valid_after_unpacking(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path / "here")
    image = dataset_dir / "danbooru_1.webp"
    for a_time_that_float_seconds_cannot_hold in (1_795_729_562_347_712_782, 1_795_729_562_000_000_001):
        os.utime(image, ns=(a_time_that_float_seconds_cannot_hold,) * 2)
        os.utime(image, (image.stat().st_mtime,) * 2)
        assert image.stat().st_mtime_ns != a_time_that_float_seconds_cannot_hold

        os.utime(image, ns=(a_time_that_float_seconds_cannot_hold,) * 2)
        archive = archive_path("miku", tmp_path / "here")
        pack_dataset(dataset_dir, archive)
        unpacked = unpack_dataset(archive, "miku", tmp_path / "there")
        assert file_signature(unpacked / image.name) == file_signature(image)


def test_archives_packed_before_exact_times_were_recorded_still_unpack(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path / "here")
    archive = archive_path("miku", tmp_path)
    with tarfile.open(archive, "w:zst") as tar:
        for file in (METADATA_FILE, "danbooru_1.webp"):
            tar.add(dataset_dir / file, arcname=f"miku/{file}")
    unpacked = unpack_dataset(archive, "miku", tmp_path / "there")
    assert (unpacked / "danbooru_1.webp").read_bytes() == b"image"
    assert (unpacked / "danbooru_1.webp").stat().st_mtime == (dataset_dir / "danbooru_1.webp").stat().st_mtime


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
