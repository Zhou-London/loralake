import math
import warnings
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from PIL import Image

MAX_BUCKETS = 9
MAX_CANDIDATES = 256
MIN_COST_IMPROVEMENT = 1e-9
DEFAULT_RESOLUTIONS = (1024,)
# diffusion-pipe 把桶的宽高比取到三位小数，把桶的宽高取到 16 的整数倍（Anima 的 pixels_round_to_multiple）
ASPECT_RATIO_DIGITS = 3
SIZE_MULTIPLE = 16

type Centers = tuple[int, ...]
type ImageSize = tuple[int, int]


def _to_size_multiple(length: float) -> int:
    return int(round(length / SIZE_MULTIPLE) * SIZE_MULTIPLE)


def bucket_size(aspect_ratio: float, resolution: int) -> ImageSize:
    # 照搬 diffusion-pipe 的 ARBucketDataset.cache_latents：面积是 resolution²，latent 缓存的目录名里带着算出来的宽高
    area = resolution**2
    width = math.sqrt(area * round(aspect_ratio, ASPECT_RATIO_DIGITS))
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
    # 每个 epoch 每张图在一个分辨率下用几次：num_repeats × cache_shuffle_num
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
        return [int(bucket) for bucket in _nearest_in_log_space(np.log(aspect_ratios), np.log(self.aspect_ratios))]


def _distance_in_log_space(log_ratios: npt.NDArray[np.float64],
                           log_centers: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    distance: npt.NDArray[np.float64] = np.abs(log_ratios[:, None] - log_centers[None, :])
    return distance


def _nearest_in_log_space(log_ratios: npt.NDArray[np.float64],
                          log_centers: npt.NDArray[np.float64]) -> npt.NDArray[np.intp]:
    # 平局取较小的宽高比：桶按宽高比从小到大排，argmin 返回第一个最小值
    return np.argmin(_distance_in_log_space(log_ratios, log_centers), axis=1)


def image_aspect_ratio(path: Path) -> float:
    with warnings.catch_warnings():
        # 只读尺寸不解码，图片再大也不用提醒
        warnings.simplefilter("ignore", Image.DecompressionBombWarning)
        with Image.open(path) as image:
            width, height = image.size
    return width / height


class _Assignment(NamedTuple):
    images_per_bucket: npt.NDArray[np.int_]
    dropped: int
    poorly_used_images: float
    cropped_images: float

    @property
    def cost(self) -> float:
        return self.poorly_used_images + self.cropped_images


class _Search:
    # 分桶规则与 diffusion-pipe 一致：每张图进入 log 空间中最近的桶（平局取较小的宽高比），
    # 每个桶把「图片数 × 每张图用的次数」截到 batch 大小的整数倍。

    def __init__(self, aspect_ratios: Iterable[float], batch_size: int, uses_of_each_image: int) -> None:
        counter = Counter(aspect_ratios)
        self.ratios = np.array(sorted(counter))
        self.log_ratios = np.log(self.ratios)
        self.counts = np.array([counter[ratio] for ratio in self.ratios])
        self.batch_size = batch_size
        self.uses_of_each_image = uses_of_each_image
        self.cumulative_share = np.cumsum(self.counts) / self.counts.sum()
        if len(self.ratios) <= MAX_CANDIDATES:
            self.candidates = list(range(len(self.ratios)))
        else:
            self.candidates = self._at_quantiles(np.linspace(0, 1, MAX_CANDIDATES, endpoint=False))

    def _at_quantiles(self, quantiles: npt.NDArray[np.float64]) -> list[int]:
        return sorted({int(np.searchsorted(self.cumulative_share, quantile)) for quantile in quantiles})

    def assign(self, centers: Centers) -> _Assignment:
        log_centers = self.log_ratios[list(centers)]
        distance = _distance_in_log_space(self.log_ratios, log_centers)
        nearest = _nearest_in_log_space(self.log_ratios, log_centers)
        images = np.bincount(nearest, weights=self.counts, minlength=len(centers)).astype(int)
        dropped = (images * self.uses_of_each_image) % self.batch_size
        # 不足一个 batch 的桶即使不丢图，batch 里也只能反复放同样几张，和这几张用不上算一样的代价
        alone_in_their_batches = np.where(images < self.batch_size, images, 0)
        poorly_used = float(np.maximum(dropped / self.uses_of_each_image, alone_in_their_batches).sum())
        cropped = float((self.counts * (1 - np.exp(-distance[np.arange(len(nearest)), nearest]))).sum())
        return _Assignment(images, int(dropped.sum()), poorly_used, cropped)

    def evenly_spread(self, buckets: int) -> Centers:
        return tuple(self._at_quantiles((np.arange(buckets) + 0.5) / buckets))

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


def plan_buckets(aspect_ratios: Iterable[float], batch_size: int, uses_of_each_image: int = 1,
                 resolutions: tuple[int, ...] = DEFAULT_RESOLUTIONS, max_buckets: int = MAX_BUCKETS) -> BucketPlan:
    aspect_ratios = list(aspect_ratios)
    if not aspect_ratios:
        return BucketPlan(aspect_ratios=(), images=(), batch_size=batch_size, dropped=0, mean_crop=0.0,
                          uses_of_each_image=uses_of_each_image, resolutions=resolutions)
    search = _Search(aspect_ratios, batch_size, uses_of_each_image)
    refined = [search.refine(search.evenly_spread(buckets))
               for buckets in range(1, min(max_buckets, len(search.ratios)) + 1)]
    best = min(refined, key=lambda centers: search.assign(centers).cost)
    assignment = search.assign(best)
    used = assignment.images_per_bucket > 0
    return BucketPlan(
        aspect_ratios=tuple(float(search.ratios[index]) for index, is_used in zip(best, used) if is_used),
        images=tuple(int(count) for count in assignment.images_per_bucket[used]),
        batch_size=batch_size,
        dropped=assignment.dropped * len(resolutions),
        mean_crop=assignment.cropped_images / int(search.counts.sum()),
        uses_of_each_image=uses_of_each_image,
        resolutions=resolutions,
    )
