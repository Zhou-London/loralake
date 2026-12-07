from dataclasses import replace
from pathlib import Path

from loralake.core.buckets import BucketPlan
from loralake.train.diffpipe import (RemovedCaches, caches_in_use, exclusive_view_access, prepare_and_hold_view,
                                     remove_stale_caches)

CACHED_FILE_SIZE = 100
OF_BUCKETS_USED_NOW = ("ar_frames_0.703_1", "cache_0.703x864x1216x1", "metadata/grouped_metadata_0.703_1",
                       "ar_frames_1.115_1", "cache_1.115x1088x976x1", "metadata/grouped_metadata_1.115_1")
OF_BUCKETS_USED_BEFORE = ("ar_frames_0.704_1", "cache_0.704x864x1216x1", "metadata/grouped_metadata_0.704_1",
                          "ar_frames_1.407_1")
OF_OTHER_RESOLUTIONS = ("cache_0.703x432x608x1", "cache_1.115x816x720x1")
NOT_OF_ANY_BUCKET = ("uncond_text_embeddings_1", "metadata/metadata_intermediate", "something_else_0.704_1")
FILE_LISTS_OF_THE_LAST_TRAINING = ("metadata.arrow", "metadata_00000_of_00008.arrow", "metadata_00007_of_00008.arrow")
OTHER_METADATA_FILES = ("grouping_keys.json", "metadata_with_captions.arrow")
BUCKETS = BucketPlan(aspect_ratios=(0.7034395973154363, 1.1145723336853222), images=(8, 4), batch_size=4, dropped=0,
                     mean_crop=0.0)


def _view_with_caches(tmp_path: Path) -> Path:
    for directory in (*OF_BUCKETS_USED_NOW, *OF_BUCKETS_USED_BEFORE, *OF_OTHER_RESOLUTIONS, *NOT_OF_ANY_BUCKET):
        cached = tmp_path / "cache" / "anima" / directory / "shard" / "data.bin"
        cached.parent.mkdir(parents=True)
        cached.write_bytes(bytes(CACHED_FILE_SIZE))
    for file in (*FILE_LISTS_OF_THE_LAST_TRAINING, *OTHER_METADATA_FILES):
        (tmp_path / "cache" / "anima" / "metadata" / file).write_bytes(b"[]")
    return tmp_path


def _metadata_files(view_dir: Path) -> set[str]:
    return {file.name for file in (view_dir / "cache" / "anima" / "metadata").iterdir() if file.is_file()}


def _cache_directories(view_dir: Path) -> set[str]:
    model_cache = view_dir / "cache" / "anima"
    return {directory.parent.relative_to(model_cache).as_posix() for directory in model_cache.rglob("shard")}


def test_only_caches_of_buckets_that_are_no_longer_used_are_removed(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    unused = (*OF_BUCKETS_USED_BEFORE, *OF_OTHER_RESOLUTIONS)
    assert remove_stale_caches(view_dir, BUCKETS) == RemovedCaches(
        directories=len(unused), size=len(unused) * CACHED_FILE_SIZE)
    assert _cache_directories(view_dir) == {*OF_BUCKETS_USED_NOW, *NOT_OF_ANY_BUCKET}
    assert _metadata_files(view_dir) == set(OTHER_METADATA_FILES)
    assert remove_stale_caches(view_dir, BUCKETS) == RemovedCaches(directories=0, size=0)


def test_latents_of_every_resolution_in_use_are_kept(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    at_three_resolutions = replace(BUCKETS, resolutions=(512, 768, 1024))
    assert remove_stale_caches(view_dir, at_three_resolutions) == RemovedCaches(
        directories=len(OF_BUCKETS_USED_BEFORE), size=len(OF_BUCKETS_USED_BEFORE) * CACHED_FILE_SIZE)
    assert _cache_directories(view_dir) == {*OF_BUCKETS_USED_NOW, *OF_OTHER_RESOLUTIONS, *NOT_OF_ANY_BUCKET}


def test_file_lists_of_the_last_training_are_removed_so_fewer_images_than_shards_can_be_listed(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    remove_stale_caches(view_dir, BUCKETS)
    assert _metadata_files(view_dir).isdisjoint(FILE_LISTS_OF_THE_LAST_TRAINING)
    assert (view_dir / "cache" / "anima" / "metadata" / "metadata_intermediate").is_dir()


def test_caches_are_left_alone_while_another_training_uses_them(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    with caches_in_use(view_dir):
        assert remove_stale_caches(view_dir, BUCKETS) is None
        assert _cache_directories(view_dir) >= set(OF_BUCKETS_USED_BEFORE)
        assert _metadata_files(view_dir) >= set(FILE_LISTS_OF_THE_LAST_TRAINING)
    assert remove_stale_caches(view_dir, BUCKETS) is not None


def test_a_view_that_was_never_trained_on_has_nothing_to_remove(tmp_path: Path) -> None:
    assert remove_stale_caches(tmp_path, BUCKETS) == RemovedCaches(directories=0, size=0)


def test_preparing_a_view_locks_out_concurrent_mutations_until_training_releases_it(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    prepared: list[str] = []
    with prepare_and_hold_view(view_dir, lambda: prepared.append("first"), BUCKETS) as removed:
        assert removed is not None
        assert prepared == ["first"]
        with exclusive_view_access(view_dir) as can_modify:
            assert not can_modify
        with prepare_and_hold_view(view_dir, lambda: prepared.append("second"), BUCKETS) as busy:
            assert busy is None
        assert prepared == ["first"]
    with exclusive_view_access(view_dir) as can_modify_after:
        assert can_modify_after
