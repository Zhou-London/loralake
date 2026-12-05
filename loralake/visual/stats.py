import csv
import math
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Self

import numpy as np
import numpy.typing as npt

from ..core.files import replaced_atomically

STEP_COLUMN = "step"

type Metrics = Mapping[str, float | None]


def _text(value: float | None) -> str:
    if value is None:
        return ""
    return str(int(value)) if value.is_integer() else str(value)


def _mean_of_finite(values: Iterable[float | None]) -> float | None:
    finite = [value for value in values if value is not None and math.isfinite(value)]
    return sum(finite) / len(finite) if finite else None


def trailing_mean(values: npt.NDArray[np.float64], averaged_steps: int) -> npt.NDArray[np.float64]:
    # 每一步是它和它前面一共 averaged_steps 步的平均，不是数字的不算；窗口里一个数字都没有时是 nan
    finite = np.isfinite(values)
    sums = np.concatenate(([0.0], np.cumsum(np.where(finite, values, 0.0))))
    counts = np.concatenate(([0], np.cumsum(finite)))
    ends = np.arange(1, len(values) + 1)
    starts = np.maximum(ends - max(averaged_steps, 1), 0)
    sums_in_window, counts_in_window = sums[ends] - sums[starts], counts[ends] - counts[starts]
    return np.where(counts_in_window > 0, sums_in_window / np.maximum(counts_in_window, 1), np.nan)


# 一步一行的指标表。指标按名字记，记到没见过的名字就多一列，所以这里不用知道训练会记哪些指标
class StepStats:
    def __init__(self) -> None:
        self.steps: list[int] = []
        self._columns: dict[str, list[float | None]] = {}

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def metrics(self) -> tuple[str, ...]:
        return tuple(self._columns)

    def record(self, step: int, metrics: Metrics) -> None:
        for name in metrics:
            self._columns.setdefault(name, [None] * len(self.steps))
        self.steps.append(step)
        for name, column in self._columns.items():
            column.append(metrics.get(name))

    def last(self, metric: str) -> float | None:
        return next((value for value in reversed(self._columns.get(metric, [])) if value is not None), None)

    def series(self, metric: str) -> npt.NDArray[np.float64]:
        values = self._columns.get(metric, [None] * len(self.steps))
        return np.array([math.nan if value is None else value for value in values], dtype=np.float64)

    def recent_mean(self, metric: str, averaged_steps: int) -> float | None:
        return _mean_of_finite(self._columns.get(metric, [])[-max(averaged_steps, 1):])

    def write(self, data_file: Path) -> None:
        with replaced_atomically(data_file) as partial, partial.open("w", encoding="utf-8", newline="") as file:
            writer = csv.writer(file)
            writer.writerow([STEP_COLUMN, *self._columns])
            writer.writerows([step, *(_text(column[row]) for column in self._columns.values())]
                             for row, step in enumerate(self.steps))

    @classmethod
    def read(cls, data_file: Path, up_to_step: int) -> Self:
        stats = cls()
        try:
            with data_file.open(encoding="utf-8", newline="") as file:
                for row in csv.DictReader(file):
                    if (step := int(row.pop(STEP_COLUMN))) <= up_to_step:
                        stats.record(step, {name: float(text) if text else None for name, text in row.items()})
        except (OSError, KeyError, ValueError, TypeError):
            return cls()
        return stats
