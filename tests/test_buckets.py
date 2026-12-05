from collections import Counter

import numpy as np
import pytest

from loralake.core.buckets import BucketPlan, bucket_size, plan_buckets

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
