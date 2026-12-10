from collections import Counter
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from loralake.core.buckets import BucketPlan, bucket_size, buckets_for_ratios, image_aspect_ratio, plan_buckets
from loralake.core.dataset import Record
from loralake.download.downloader import convert_to_webp
from loralake.preprocess.fingerprint import open_on_white
from loralake.preprocess.passes.materialize import materialize_view

BATCH_SIZE = 4


@pytest.mark.parametrize("images", [3, 37, 400])
def test_every_image_is_counted_in_the_bucket_it_is_nearest_to(images: int) -> None:
    aspect_ratios = [float(ratio) for ratio in np.exp(np.random.default_rng(images).normal(-0.3, 0.4, images))]
    plan = plan_buckets(aspect_ratios, BATCH_SIZE)
    in_bucket = Counter(plan.buckets_of(aspect_ratios))
    assert tuple(in_bucket[bucket] for bucket in range(len(plan.aspect_ratios))) == plan.images
    assert plan.dropped == sum(count % BATCH_SIZE for count in plan.images)
    assert plan.steps_per_epoch == sum(count // BATCH_SIZE for count in plan.images)


def test_an_image_halfway_between_two_buckets_goes_to_the_narrower_one() -> None:
    plan = BucketPlan(aspect_ratios=(0.5, 2.0), images=(1, 1), batch_size=1, dropped=0, mean_crop=0.0)
    assert plan.buckets_of([0.4, 1.0, 1.01, 3.0]) == [0, 0, 1, 1]


def test_no_images_need_no_buckets() -> None:
    plan = plan_buckets([], BATCH_SIZE)
    assert plan == BucketPlan(aspect_ratios=(), images=(), batch_size=BATCH_SIZE, dropped=0, mean_crop=0.0)
    assert plan.steps_per_epoch == 0


def test_using_every_image_a_batch_of_times_leaves_nothing_out() -> None:
    aspect_ratios = [float(ratio) for ratio in np.exp(np.random.default_rng(0).normal(-0.3, 0.4, 37))]
    once = plan_buckets(aspect_ratios, BATCH_SIZE)
    repeated = plan_buckets(aspect_ratios, BATCH_SIZE, uses_of_each_image=BATCH_SIZE)
    assert once.dropped > 0
    assert (repeated.dropped, repeated.steps_per_epoch, sum(repeated.images)) == (0, 37, 37)
    assert repeated.buckets_smaller_than_a_batch == 0


def test_uses_that_do_not_divide_into_batches_are_cut_off() -> None:
    plan = plan_buckets([1.0] * 23, BATCH_SIZE, uses_of_each_image=10)
    assert (plan.images, plan.dropped, plan.steps_per_epoch) == ((23,), 2, 57)


def test_a_few_odd_images_join_a_bucket_rather_than_fill_batches_alone() -> None:
    plan = plan_buckets([0.7] * 20 + [0.75] * 2, BATCH_SIZE, uses_of_each_image=BATCH_SIZE)
    assert (plan.aspect_ratios, plan.images) == ((0.7,), (22,))


def test_every_resolution_cuts_its_own_buckets_to_whole_batches() -> None:
    at_one = plan_buckets([1.0] * 23, BATCH_SIZE, uses_of_each_image=10)
    at_three = plan_buckets([1.0] * 23, BATCH_SIZE, uses_of_each_image=10, resolutions=(512, 768, 1024))
    assert (at_three.aspect_ratios, at_three.images) == (at_one.aspect_ratios, at_one.images)
    assert (at_three.dropped, at_three.steps_per_epoch) == (3 * at_one.dropped, 3 * at_one.steps_per_epoch)
    assert (at_one.uses_of_each_image_in_an_epoch, at_three.uses_of_each_image_in_an_epoch) == (10, 30)


@pytest.mark.parametrize(("aspect_ratio", "resolution", "size"), [
    (1.0, 1024, (1024, 1024)),
    (0.7080078125, 1024, (864, 1216)),
    (0.6, 1024, (800, 1328)),
    (0.9389, 1024, (992, 1056)),
    (0.7080078125, 512, (432, 608)),
])
def test_bucket_sizes_are_the_ones_diffusion_pipe_names_its_latent_caches_after(
        aspect_ratio: float, resolution: int, size: tuple[int, int]) -> None:
    assert bucket_size(aspect_ratio, resolution) == size


def test_ratios_that_round_to_the_same_pixel_dimensions_are_merged_into_one_bucket() -> None:
    ratios = [0.7017] * 10 + [0.7031] * 42 + [0.7083] * 24 + [1.0] * 8 + [1.4066] * 12
    assert {bucket_size(r, 768) for r in (0.7017, 0.7031, 0.7083)} == {(640, 912)}
    plan = plan_buckets(ratios, batch_size=8, uses_of_each_image=8, resolutions=(768,))
    sizes = [tuple(plan.sizes_of(ratio)) for ratio in plan.aspect_ratios]
    assert len(set(sizes)) == len(sizes)
    assert ((640, 912),) in sizes
    assert plan.images[sizes.index(((640, 912),))] == 76


def test_mean_crop_reflects_the_quantized_pixel_box_rather_than_the_raw_ratio() -> None:
    plan = plan_buckets([0.71] * 8, batch_size=4, resolutions=(1024,))
    width, height = plan.sizes_of(plan.aspect_ratios[0])[0]
    expected_crop = 1 - min(0.71 / (width / height), (width / height) / 0.71)
    assert plan.mean_crop == pytest.approx(expected_crop)


def test_exif_rotated_images_use_their_upright_dimensions_and_pixels(tmp_path: Path) -> None:
    # 存储为 128×64 横图，EXIF Orientation=6（顺时针旋转 90° 后应为 64×128 竖图）
    stored = Image.new("RGB", (128, 64), (20, 40, 200))
    exif = Image.Exif()
    exif[0x0112] = 6
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    src = dataset_dir / "danbooru_1.jpg"
    stored.save(src, exif=exif)

    assert image_aspect_ratio(src) == pytest.approx(64 / 128)
    assert open_on_white(src).size == (64, 128)

    view_dir = tmp_path / "view"
    record = Record("danbooru", 1, "danbooru_1.jpg")
    materialize_view(dataset_dir, [record], view_dir, lambda _: "1girl")
    with Image.open(view_dir / "danbooru_1.jpg") as in_view:
        assert in_view.size == (64, 128)
        assert in_view.getexif().get(0x0112, 1) == 1

    webp_src = tmp_path / "raw.jpg"
    stored.save(webp_src, exif=exif)
    webp_dst = tmp_path / "upright.webp"
    assert convert_to_webp(webp_src, webp_dst) == (64, 128)
    with Image.open(webp_dst) as converted:
        assert converted.size == (64, 128)


def test_copied_view_image_is_refreshed_when_mtime_changes_even_with_same_file_size(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    from loralake.preprocess.passes import materialize as views

    monkeypatch.setattr(views, "_try_hard_link", lambda _src, _dst: False)
    dataset_dir, view_dir = tmp_path / "dataset", tmp_path / "view"
    dataset_dir.mkdir()
    src = dataset_dir / "danbooru_1.bin"
    src.write_bytes(b"aaaa")
    record = Record("danbooru", 1, "danbooru_1.bin")
    assert materialize_view(dataset_dir, [record], view_dir, lambda _: "tag").copied == 1
    assert (view_dir / "danbooru_1.bin").read_bytes() == b"aaaa"

    src.write_bytes(b"bbbb")
    os.utime(src, ns=(src.stat().st_atime_ns, src.stat().st_mtime_ns + 1_000_000))
    assert materialize_view(dataset_dir, [record], view_dir, lambda _: "tag").copied == 1
    assert (view_dir / "danbooru_1.bin").read_bytes() == b"bbbb"


def test_tiny_adjacent_micro_buckets_are_merged_and_min_bucket_size_is_enforced() -> None:
    # 4 张 0.688（640×928）紧挨着 65 张 0.707（640×912），不应为 1.7% 裁切差单独拆出 4 张图的微桶
    ratios = [0.688] * 4 + [0.707] * 65 + [1.412] * 12
    plan = plan_buckets(ratios, batch_size=4, uses_of_each_image=4, resolutions=(768,))
    assert (plan.aspect_ratios, plan.images) == ((0.707, 1.412), (69, 12))

    # 显式指定 min_bucket_size 时，不足该张数的桶自动并入最近邻桶
    merged = plan_buckets(ratios, batch_size=4, uses_of_each_image=4, resolutions=(768,), min_bucket_size=20)
    assert (merged.aspect_ratios, merged.images) == ((0.707,), (81,))

    # 手动给定桶列表（例如在 --review 里并入邻桶后留下的列表）自动去重并丢掉空桶
    custom = buckets_for_ratios(ratios, [1.412, 0.707, 0.708, 2.5], batch_size=4, uses_of_each_image=4,
                                resolutions=(768,))
    assert (custom.aspect_ratios, custom.images) == ((0.707, 1.412), (69, 12))
