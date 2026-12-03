from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from PIL import Image

MAX_BUCKETS = 9
MAX_CANDIDATES = 256
MIN_COST_IMPROVEMENT = 1e-9

type Centers = tuple[int, ...]


@dataclass(frozen=True)
class BucketPlan:
    aspect_ratios: tuple[float, ...]
    images: tuple[int, ...]
    batch_size: int
    dropped: int
    mean_crop: float

    @property
    def steps_per_epoch(self) -> int:
        return sum(count // self.batch_size for count in self.images)

    @property
    def most_common_aspect_ratio(self) -> float:
        return self.aspect_ratios[max(range(len(self.images)), key=self.images.__getitem__)]


def image_aspect_ratio(path: Path) -> float:
    with Image.open(path) as image:
        width, height = image.size
    return width / height


class _Assignment(NamedTuple):
    images_per_bucket: npt.NDArray[np.int_]
    dropped: int
    cropped_images: float

    @property
    def cost(self) -> float:
        return self.dropped + self.cropped_images


class _Search:
    # 分桶规则与 diffusion-pipe 一致：每张图进入 log 空间中最近的桶（平局取较小的宽高比），
    # 每个桶只保留 batch 大小整数倍的图片。

    def __init__(self, aspect_ratios: Iterable[float], batch_size: int) -> None:
        counter = Counter(aspect_ratios)
        self.ratios = np.array(sorted(counter))
        self.log_ratios = np.log(self.ratios)
        self.counts = np.array([counter[ratio] for ratio in self.ratios])
        self.batch_size = batch_size
        self.cumulative_share = np.cumsum(self.counts) / self.counts.sum()
        if len(self.ratios) <= MAX_CANDIDATES:
            self.candidates = list(range(len(self.ratios)))
        else:
            self.candidates = self._at_quantiles(np.linspace(0, 1, MAX_CANDIDATES, endpoint=False))

    def _at_quantiles(self, quantiles: npt.NDArray[np.float64]) -> list[int]:
        return sorted({int(np.searchsorted(self.cumulative_share, quantile)) for quantile in quantiles})

    def assign(self, centers: Centers) -> _Assignment:
        log_centers = self.log_ratios[list(centers)]
        distance = np.abs(self.log_ratios[:, None] - log_centers[None, :])
        nearest = np.argmin(distance, axis=1)
        images = np.bincount(nearest, weights=self.counts, minlength=len(centers)).astype(int)
        dropped = int((images % self.batch_size).sum())
        cropped = float((self.counts * (1 - np.exp(-distance[np.arange(len(nearest)), nearest]))).sum())
        return _Assignment(images, dropped, cropped)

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


def plan_buckets(aspect_ratios: Iterable[float], batch_size: int, max_buckets: int = MAX_BUCKETS) -> BucketPlan:
    search = _Search(aspect_ratios, batch_size)
    refined = [search.refine(search.evenly_spread(buckets))
               for buckets in range(1, min(max_buckets, len(search.ratios)) + 1)]
    best = min(refined, key=lambda centers: search.assign(centers).cost)
    assignment = search.assign(best)
    used = assignment.images_per_bucket > 0
    return BucketPlan(
        aspect_ratios=tuple(float(search.ratios[index]) for index, is_used in zip(best, used) if is_used),
        images=tuple(int(count) for count in assignment.images_per_bucket[used]),
        batch_size=batch_size,
        dropped=assignment.dropped,
        mean_crop=assignment.cropped_images / int(search.counts.sum()),
    )
