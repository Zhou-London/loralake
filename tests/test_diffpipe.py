from pathlib import Path

from loralake.train.buckets import BucketPlan
from loralake.train.diffpipe import RemovedCaches, caches_in_use, remove_caches_of_other_buckets

CACHED_FILE_SIZE = 100
OF_BUCKETS_USED_NOW = ("ar_frames_0.703_1", "cache_0.703x864x1216x1", "metadata/grouped_metadata_0.703_1",
                       "ar_frames_1.115_1", "cache_1.115x1088x976x1", "metadata/grouped_metadata_1.115_1")
OF_BUCKETS_USED_BEFORE = ("ar_frames_0.704_1", "cache_0.704x864x1216x1", "metadata/grouped_metadata_0.704_1",
                          "ar_frames_1.407_1")
NOT_OF_ANY_BUCKET = ("uncond_text_embeddings_1", "metadata/metadata_intermediate", "something_else_0.704_1")
BUCKETS = BucketPlan(aspect_ratios=(0.7034395973154363, 1.1145723336853222), images=(8, 4), batch_size=4, dropped=0,
                     mean_crop=0.0)


def _view_with_caches(tmp_path: Path) -> Path:
    for directory in (*OF_BUCKETS_USED_NOW, *OF_BUCKETS_USED_BEFORE, *NOT_OF_ANY_BUCKET):
        cached = tmp_path / "cache" / "anima" / directory / "shard" / "data.bin"
        cached.parent.mkdir(parents=True)
        cached.write_bytes(bytes(CACHED_FILE_SIZE))
    (tmp_path / "cache" / "anima" / "metadata" / "grouping_keys.json").write_text("[]", encoding="utf-8")
    return tmp_path


def _cache_directories(view_dir: Path) -> set[str]:
    model_cache = view_dir / "cache" / "anima"
    return {directory.parent.relative_to(model_cache).as_posix() for directory in model_cache.rglob("shard")}


def test_only_caches_of_buckets_that_are_no_longer_used_are_removed(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    assert remove_caches_of_other_buckets(view_dir, BUCKETS) == RemovedCaches(
        directories=len(OF_BUCKETS_USED_BEFORE), size=len(OF_BUCKETS_USED_BEFORE) * CACHED_FILE_SIZE)
    assert _cache_directories(view_dir) == {*OF_BUCKETS_USED_NOW, *NOT_OF_ANY_BUCKET}
    assert (view_dir / "cache" / "anima" / "metadata" / "grouping_keys.json").exists()
    assert remove_caches_of_other_buckets(view_dir, BUCKETS) == RemovedCaches(directories=0, size=0)


def test_caches_are_left_alone_while_another_training_uses_them(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    with caches_in_use(view_dir):
        assert remove_caches_of_other_buckets(view_dir, BUCKETS) is None
        assert _cache_directories(view_dir) >= set(OF_BUCKETS_USED_BEFORE)
    assert remove_caches_of_other_buckets(view_dir, BUCKETS) is not None


def test_a_view_that_was_never_trained_on_has_nothing_to_remove(tmp_path: Path) -> None:
    assert remove_caches_of_other_buckets(tmp_path, BUCKETS) == RemovedCaches(directories=0, size=0)
