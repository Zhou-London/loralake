import math
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt

from .dataset import Record
from .images import ImageSize, image_size

MAX_BUCKETS = 9
MAX_CANDIDATES = 256
MIN_COST_IMPROVEMENT = 1e-9
# 多拆出一个桶至少要省下这么多张图的等效裁切面积，避免只为几张图 1%～2% 的微弱裁切差切出微桶
EXTRA_BUCKET_COST = 0.25
# 桶内张数刚够 1 个 batch 时仍然每次只能把同一批图绑在一起训练，不足 2 个 batch 时按缺口施加平滑惩罚
LOW_DIVERSITY_WEIGHT = 0.1
DEFAULT_RESOLUTIONS = (1024,)
# diffusion-pipe 把桶的宽高比取到三位小数，把桶的宽高取到 16 的整数倍（Anima 的 pixels_round_to_multiple）
ASPECT_RATIO_DIGITS = 3
MIN_ROUNDED_ASPECT_RATIO = 0.001
SIZE_MULTIPLE = 16

type Centers = tuple[int, ...]
type BucketSizes = tuple[ImageSize, ...]


def _to_size_multiple(length: float) -> int:
    return int(round(length / SIZE_MULTIPLE) * SIZE_MULTIPLE)


def _rounded_aspect_ratio(aspect_ratio: float) -> float:
    return max(round(aspect_ratio, ASPECT_RATIO_DIGITS), MIN_ROUNDED_ASPECT_RATIO)


def bucket_size(aspect_ratio: float, resolution: int) -> ImageSize:
    # 照搬 diffusion-pipe 的 ARBucketDataset.cache_latents：面积是 resolution²，latent 缓存的目录名里带着算出来的宽高
    area = resolution**2
    width = math.sqrt(area * _rounded_aspect_ratio(aspect_ratio))
    return _to_size_multiple(width), _to_size_multiple(area / width)


@dataclass(frozen=True)
class BucketPlan:
    aspect_ratios: tuple[float, ...]
    images: tuple[int, ...]
    batch_size: int
    # 每个 epoch 里凑不满 batch、被 diffusion-pipe 截掉的使用次数，各分辨率合计。
    # 只有一个分辨率、每张图只用一次时就是用不上的张数
    dropped: int
    mean_crop: float
    # 每个 epoch 每张图在一个分辨率下用几次
    uses_of_each_image: int = 1
    # diffusion-pipe 在每个分辨率下把所有图各过一遍，每个分辨率的每个桶单独截到 batch 的整数倍
    resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS

    @property
    def steps_per_epoch(self) -> int:
        in_one_resolution = sum(count * self.uses_of_each_image // self.batch_size for count in self.images)
        return in_one_resolution * len(self.resolutions)

    @property
    def uses_of_each_image_in_an_epoch(self) -> int:
        return self.uses_of_each_image * len(self.resolutions)

    def sizes_of(self, aspect_ratio: float) -> list[ImageSize]:
        return [bucket_size(aspect_ratio, resolution) for resolution in self.resolutions]

    @property
    def buckets_smaller_than_a_batch(self) -> int:
        return sum(count < self.batch_size for count in self.images)

    @property
    def most_common_aspect_ratio(self) -> float:
        return self.aspect_ratios[max(range(len(self.images)), key=self.images.__getitem__)]

    def buckets_of(self, aspect_ratios: Sequence[float]) -> list[int]:
        centers = [_rounded_aspect_ratio(ratio) for ratio in self.aspect_ratios]
        return [int(bucket) for bucket in _nearest_in_log_space(np.log(aspect_ratios), np.log(centers))]


def _distance_in_log_space(log_ratios: npt.NDArray[np.float64],
                           log_centers: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    distance: npt.NDArray[np.float64] = np.abs(log_ratios[:, None] - log_centers[None, :])
    return distance


def _nearest_in_log_space(log_ratios: npt.NDArray[np.float64],
                          log_centers: npt.NDArray[np.float64]) -> npt.NDArray[np.intp]:
    # 平局取较小的宽高比：桶按宽高比从小到大排，argmin 返回第一个最小值
    return np.argmin(_distance_in_log_space(log_ratios, log_centers), axis=1)


def image_aspect_ratio(path: Path) -> float:
    width, height = image_size(path)
    return width / height


def record_aspect_ratio(dataset_dir: Path, record: Record) -> float:
    if record.crop_box is not None:
        x1, y1, x2, y2 = record.crop_box
        return (x2 - x1) / max(1, y2 - y1)
    return image_aspect_ratio(dataset_dir / record.file)


class _Assignment(NamedTuple):
    images_per_bucket: npt.NDArray[np.int_]
    dropped: int
    poorly_used_images: float
    cropped_images: float
    regularization: float

    @property
    def cost(self) -> float:
        return self.poorly_used_images + self.cropped_images + self.regularization


def _distinct_pixel_candidates(sampled_ratios: Sequence[float], raw_counts: Counter[float],
                               rounded_counts: Counter[float],
                               resolutions: tuple[int, ...]) -> list[tuple[float, float, BucketSizes]]:
    by_sizes: dict[BucketSizes, list[float]] = {}
    for raw_ratio in sampled_ratios:
        rounded = _rounded_aspect_ratio(raw_ratio)
        sizes = tuple(bucket_size(rounded, resolution) for resolution in resolutions)
        by_sizes.setdefault(sizes, []).append(raw_ratio)

    chosen: list[tuple[float, float, BucketSizes]] = []
    for sizes, candidates in by_sizes.items():
        mean_pixel_log_ratio = sum(math.log(width / height) for width, height in sizes) / len(sizes)
        best_raw = min(
            candidates,
            key=lambda raw: (
                abs(math.log(_rounded_aspect_ratio(raw)) - mean_pixel_log_ratio),
                -rounded_counts[_rounded_aspect_ratio(raw)],
                -raw_counts[raw],
                abs(math.log(raw) - mean_pixel_log_ratio),
                raw,
            ),
        )
        chosen.append((best_raw, _rounded_aspect_ratio(best_raw), sizes))
    return sorted(chosen, key=lambda item: (item[1], item[0]))


class _Search:
    # 分桶规则与 diffusion-pipe 一致：桶的宽高比取三位小数，每张图进入 log 空间中最近的桶（平局取较小的宽高比）；
    # 候选桶按 16px 取整后的实际像素尺寸去重，避免把缩放到同一尺寸的图片拆进多个互不相通的桶。

    def __init__(self, aspect_ratios: Iterable[float], batch_size: int, uses_of_each_image: int,
                 resolutions: tuple[int, ...]) -> None:
        counter = Counter(aspect_ratios)
        self.ratios = np.array(sorted(counter), dtype=np.float64)
        self.log_ratios = np.log(self.ratios)
        self.counts = np.array([counter[ratio] for ratio in self.ratios])
        self.total_images = int(self.counts.sum())
        self.batch_size = batch_size
        self.uses_of_each_image = uses_of_each_image
        raw_share = np.cumsum(self.counts) / self.total_images
        if len(self.ratios) <= MAX_CANDIDATES:
            sampled_indices = list(range(len(self.ratios)))
        else:
            sampled_indices = self._at_quantiles(raw_share, np.linspace(0, 1, MAX_CANDIDATES, endpoint=False))
        rounded_counts: Counter[float] = Counter()
        for ratio, count in counter.items():
            rounded_counts[_rounded_aspect_ratio(ratio)] += count

        distinct = _distinct_pixel_candidates([float(self.ratios[i]) for i in sampled_indices],
                                              counter, rounded_counts, resolutions)
        self.candidate_ratios = np.array([raw for raw, _, _ in distinct], dtype=np.float64)
        self.candidate_log_ratios = np.log(np.array([rounded for _, rounded, _ in distinct], dtype=np.float64))
        self.candidate_pixel_log_ratios = np.array(
            [[math.log(width / height) for width, height in sizes] for _, _, sizes in distinct], dtype=np.float64)
        nearest_candidate = _nearest_in_log_space(self.log_ratios, self.candidate_log_ratios)
        candidate_weights = np.bincount(nearest_candidate, weights=self.counts, minlength=len(distinct))
        self.candidate_share = np.cumsum(candidate_weights) / candidate_weights.sum()
        self.candidates = list(range(len(distinct)))

    @staticmethod
    def _at_quantiles(cumulative_share: npt.NDArray[np.float64], quantiles: npt.NDArray[np.float64]) -> list[int]:
        last = len(cumulative_share) - 1
        return sorted({min(int(np.searchsorted(cumulative_share, quantile)), last) for quantile in quantiles})

    def assign(self, centers: Centers) -> _Assignment:
        chosen = list(centers)
        log_centers = self.candidate_log_ratios[chosen]
        nearest = _nearest_in_log_space(self.log_ratios, log_centers)
        images = np.bincount(nearest, weights=self.counts, minlength=len(chosen)).astype(int)
        dropped = (images * self.uses_of_each_image) % self.batch_size
        # 不足一个 batch 的桶即使不丢图，batch 里也只能反复放同样几张，和这几张用不上算一样的代价
        alone_in_their_batches = np.where(images < self.batch_size, images, 0)
        poorly_used = float(np.maximum(dropped / self.uses_of_each_image, alone_in_their_batches).sum())
        assigned_pixel_log_ratios = self.candidate_pixel_log_ratios[np.asarray(chosen)[nearest]]
        pixel_distance = np.abs(self.log_ratios[:, None] - assigned_pixel_log_ratios)
        cropped = float((self.counts * (1 - np.exp(-pixel_distance)).mean(axis=1)).sum())

        used_buckets = int(np.count_nonzero(images > 0))
        extra_buckets = max(used_buckets - 1, 0) * EXTRA_BUCKET_COST
        low_diversity = 0.0
        if self.total_images >= 2 * self.batch_size and used_buckets > 1:
            short_of_two_batches = np.where(
                (images >= self.batch_size) & (images < 2 * self.batch_size),
                2 * self.batch_size - images,
                0,
            )
            low_diversity = float(short_of_two_batches.sum()) * LOW_DIVERSITY_WEIGHT
        return _Assignment(images, int(dropped.sum()), poorly_used, cropped, extra_buckets + low_diversity)

    def evenly_spread(self, buckets: int) -> Centers:
        picked = set(self._at_quantiles(self.candidate_share, (np.arange(buckets) + 0.5) / buckets))
        if len(picked) < buckets:
            for extra in np.linspace(0, len(self.candidates) - 1, buckets, dtype=int):
                picked.add(int(extra))
                if len(picked) == buckets:
                    break
        for extra in self.candidates:
            if len(picked) >= buckets:
                break
            picked.add(extra)
        return tuple(sorted(picked))

    def refine(self, centers: Centers) -> Centers:
        best_cost = self.assign(centers).cost
        improved = True
        while improved:
            improved = False
            for position in range(len(centers)):
                for candidate in self.candidates:
                    if candidate in centers:
                        continue
                    moved = tuple(sorted(centers[:position] + (candidate,) + centers[position + 1:]))
                    if (cost := self.assign(moved).cost) < best_cost - MIN_COST_IMPROVEMENT:
                        centers, best_cost, improved = moved, cost, True
        return centers

    def merge_small_buckets(self, centers: Centers, min_bucket_size: int) -> Centers:
        centers = tuple(index for index, count in zip(centers, self.assign(centers).images_per_bucket) if count > 0)
        if min_bucket_size <= 0:
            return centers
        while len(centers) > 1:
            images = self.assign(centers).images_per_bucket
            smallest = int(images.min())
            if smallest >= min_bucket_size:
                break
            candidates_to_drop = [pos for pos, count in enumerate(images) if count <= smallest]
            drop_pos = min(
                candidates_to_drop,
                key=lambda pos: self.assign(centers[:pos] + centers[pos + 1:]).cropped_images,
            )
            centers = centers[:drop_pos] + centers[drop_pos + 1:]
            centers = tuple(index for index, count in zip(centers, self.assign(centers).images_per_bucket) if count > 0)
        return centers


def buckets_for_ratios(aspect_ratios: Iterable[float], bucket_ratios: Sequence[float], batch_size: int,
                       uses_of_each_image: int = 1,
                       resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS) -> BucketPlan:
    ratios_list = list(aspect_ratios)
    if not ratios_list or not bucket_ratios:
        return BucketPlan(aspect_ratios=(), images=(), batch_size=batch_size, dropped=0, mean_crop=0.0,
                          uses_of_each_image=uses_of_each_image, resolutions=resolutions)
    # 按像素尺寸合并重复桶并从小到大排列，与 diffusion-pipe 的 dedup_and_sort 对齐
    by_sizes: dict[BucketSizes, float] = {}
    for raw in sorted(bucket_ratios, key=lambda r: (_rounded_aspect_ratio(r), r)):
        sizes = tuple(bucket_size(raw, resolution) for resolution in resolutions)
        by_sizes.setdefault(sizes, raw)
    deduped = list(by_sizes.values())

    counter = Counter(ratios_list)
    unique_ratios = np.array(sorted(counter), dtype=np.float64)
    counts = np.array([counter[ratio] for ratio in unique_ratios])
    log_ratios = np.log(unique_ratios)
    log_centers = np.log(np.array([_rounded_aspect_ratio(r) for r in deduped], dtype=np.float64))
    nearest = _nearest_in_log_space(log_ratios, log_centers)
    images = np.bincount(nearest, weights=counts, minlength=len(deduped)).astype(int)

    used_indices = [i for i, count in enumerate(images) if count > 0]
    if used_indices != list(range(len(deduped))):
        return buckets_for_ratios(ratios_list, [deduped[i] for i in used_indices], batch_size,
                                  uses_of_each_image, resolutions)

    pixel_log_ratios = np.array(
        [[math.log(width / height) for width, height in tuple(bucket_size(r, res) for res in resolutions)]
         for r in deduped],
        dtype=np.float64,
    )
    pixel_distance = np.abs(log_ratios[:, None] - pixel_log_ratios[nearest])
    cropped = float((counts * (1 - np.exp(-pixel_distance)).mean(axis=1)).sum())
    dropped = int(((images * uses_of_each_image) % batch_size).sum()) * len(resolutions)
    return BucketPlan(
        aspect_ratios=tuple(float(r) for r in deduped),
        images=tuple(int(c) for c in images),
        batch_size=batch_size,
        dropped=dropped,
        mean_crop=cropped / int(counts.sum()),
        uses_of_each_image=uses_of_each_image,
        resolutions=resolutions,
    )


def plan_buckets(aspect_ratios: Iterable[float], batch_size: int, uses_of_each_image: int = 1,
                 resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS, max_buckets: int = MAX_BUCKETS,
                 min_bucket_size: int = 0) -> BucketPlan:
    aspect_ratios = list(aspect_ratios)
    if not aspect_ratios:
        return BucketPlan(aspect_ratios=(), images=(), batch_size=batch_size, dropped=0, mean_crop=0.0,
                          uses_of_each_image=uses_of_each_image, resolutions=resolutions)
    search = _Search(aspect_ratios, batch_size, uses_of_each_image, resolutions)
    refined = [search.refine(search.evenly_spread(buckets))
               for buckets in range(1, min(max_buckets, len(search.candidates)) + 1)]
    best = min(refined, key=lambda centers: search.assign(centers).cost)
    merged = search.merge_small_buckets(best, min_bucket_size)
    assignment = search.assign(merged)
    used = assignment.images_per_bucket > 0
    return BucketPlan(
        aspect_ratios=tuple(float(search.candidate_ratios[index]) for index, is_used in zip(merged, used) if is_used),
        images=tuple(int(count) for count in assignment.images_per_bucket[used]),
        batch_size=batch_size,
        dropped=assignment.dropped * len(resolutions),
        mean_crop=assignment.cropped_images / search.total_images,
        uses_of_each_image=uses_of_each_image,
        resolutions=resolutions,
    )
