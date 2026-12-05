import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import numpy as np
import numpy.typing as npt

from ..core.files import replaced_atomically
from .stats import StepStats, trailing_mean

if TYPE_CHECKING:
    from matplotlib.axes import Axes

WIDTH, HEIGHT = 1600, 800
DOTS_PER_INCH = 100
PADDING_INCHES = 0.3
SURFACE = "#ffffff"
TEXT = "#191919"
SECONDARY_TEXT = "#666666"
GRID = "#e6e6e6"
AXIS = "#bebebe"
AVERAGE_LINE = "#257de0"
EACH_STEP_LINE = "#b3d2f4"
LIMIT_LINE = "#d9534f"
TITLE_SIZE, LABEL_SIZE = 18, 13
AVERAGE_LINE_WIDTH, EACH_STEP_LINE_WIDTH, LIMIT_LINE_WIDTH = 2.0, 0.7, 1.2
# 单步的值（比如 loss）主要随抽到的时间步跳动，纵轴只包住中间这一段，才看得清均值的走向；跳出去的部分画到图框为止
SHOWN_QUANTILES_OF_EACH_STEP = (0.05, 0.95)
MARGIN_SHARE_OF_VALUE_RANGE = 0.05
# 对数纵轴上所有的值都画得下。界线离最大的值不到这么多倍时，把纵轴延到界线，看得出离它还有多远；再远就不画
LIMIT_SHOWN_WITHIN_TIMES_OF_HIGHEST = 10.0
# 对数纵轴默认只在 10 的整数次幂上有刻度，值都在一两个数量级里时就只剩一两条线，所以范围不宽时在 2 和 5 的倍数上也画
LOG_TICKS_IN_EACH_DECADE = (1.0, 2.0, 5.0)
MOST_DECADES_WITH_TICKS_WITHIN = 3.0


# 一张图：文件名，和怎么把统计画到坐标系上。要加一种新的图，写一个有这两样的类就行
class Chart(Protocol):
    @property
    def file_name(self) -> str: ...

    # 没有可画的数据时返回 False，这张图就不写文件
    def draw(self, axes: "Axes", stats: StepStats, averaged_steps: int) -> bool: ...


def _style(axes: "Axes", title: str) -> None:
    from matplotlib.ticker import MaxNLocator, StrMethodFormatter

    axes.set_title(title, loc="left", fontsize=TITLE_SIZE, color=TEXT, pad=18)
    axes.set_xlabel("step", fontsize=LABEL_SIZE, color=SECONDARY_TEXT, labelpad=10)
    axes.xaxis.set_major_locator(MaxNLocator(integer=True))
    axes.xaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    axes.tick_params(colors=SECONDARY_TEXT, labelsize=LABEL_SIZE, length=0, pad=8)
    axes.grid(axis="y", color=GRID, linewidth=1)
    axes.set_axisbelow(True)
    for side in ("top", "left", "right"):
        axes.spines[side].set_visible(False)
    axes.spines["bottom"].set_color(AXIS)


def _use_log_scale(axes: "Axes", low: float, high: float) -> None:
    from matplotlib.ticker import LogLocator, NullLocator, StrMethodFormatter

    axes.set_yscale("log")
    within_each_decade = math.log10(high / low) <= MOST_DECADES_WITH_TICKS_WITHIN
    axes.yaxis.set_major_locator(LogLocator(subs=LOG_TICKS_IN_EACH_DECADE if within_each_decade else (1.0,)))
    # 刻度写成普通的数，不写成 10 的几次方
    axes.yaxis.set_major_formatter(StrMethodFormatter("{x:g}"))
    axes.yaxis.set_minor_locator(NullLocator())


def _with_margin(low: float, high: float) -> tuple[float, float]:
    margin = (high - low) * MARGIN_SHARE_OF_VALUE_RANGE or abs(high) * MARGIN_SHARE_OF_VALUE_RANGE or 1e-6
    return low - margin, high + margin


def _range_around_the_average(values: npt.NDArray[np.float64],
                              averages: npt.NDArray[np.float64]) -> tuple[float, float]:
    low_quantile, high_quantile = np.nanquantile(values, SHOWN_QUANTILES_OF_EACH_STEP)
    return _with_margin(min(float(low_quantile), float(np.nanmin(averages))),
                        max(float(high_quantile), float(np.nanmax(averages))))


def _range_of_every_step(values: npt.NDArray[np.float64], limit: float | None) -> tuple[float, float]:
    low, high = float(np.nanmin(values)), float(np.nanmax(values))
    if limit is not None and high < limit <= high * LIMIT_SHOWN_WITHIN_TIMES_OF_HIGHEST:
        high = limit
    low_exponent, high_exponent = _with_margin(math.log10(low), math.log10(high))
    return 10 ** low_exponent, 10 ** high_exponent


# 指标不该越过的一个值，比如梯度裁剪的阈值；落在纵轴范围里时画成一条横线
@dataclass(frozen=True)
class Limit:
    value: float
    label: str


# 一个指标随步数的变化：浅色是每一步的值，深色是最近若干步的平均
@dataclass(frozen=True)
class MetricOverSteps:
    metric: str
    # 单步的值相差几十上百倍、大的那些正是要看的指标（比如梯度范数）用对数纵轴，每一步都画在图里；
    # 不是正数的值在对数纵轴上画不出来，和不是数字的一样留空
    log_scale: bool = False
    limit: Limit | None = None

    @property
    def file_name(self) -> str:
        return f"{self.metric}.png"

    def draw(self, axes: "Axes", stats: StepStats, averaged_steps: int) -> bool:
        values = stats.series(self.metric)
        values[~np.isfinite(values) | (self.log_scale & (values <= 0))] = np.nan
        if np.isnan(values).all():
            return False
        steps = np.array(stats.steps)
        averages = trailing_mean(values, averaged_steps)
        marker = "o" if len(steps) == 1 else None
        axes.plot(steps, values, color=EACH_STEP_LINE, linewidth=EACH_STEP_LINE_WIDTH, marker=marker,
                  label="each step")
        axes.plot(steps, averages, color=AVERAGE_LINE, linewidth=AVERAGE_LINE_WIDTH, marker=marker,
                  label=f"mean of last {averaged_steps:,} steps")
        if self.log_scale:
            low, high = _range_of_every_step(values, self.limit.value if self.limit else None)
            _use_log_scale(axes, low, high)
        else:
            low, high = _range_around_the_average(values, averages)
        if self.limit is not None and low <= self.limit.value <= high:
            axes.axhline(self.limit.value, color=LIMIT_LINE, linewidth=LIMIT_LINE_WIDTH, linestyle="--",
                         label=self.limit.label)
        axes.set_ylim(low, high)
        if len(steps) > 1:
            axes.set_xlim(steps[0], steps[-1])
        _style(axes, self.metric)
        axes.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=3, frameon=False, fontsize=LABEL_SIZE,
                    labelcolor=SECONDARY_TEXT, reverse=True, borderaxespad=0.6)
        return True


def write_charts(charts: Iterable[Chart], stats: StepStats, averaged_steps: int, directory: Path) -> list[Path]:
    # matplotlib 导入要零点几秒，只有画图时才用得上，不让每条 llk 命令都等它
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.layout_engine import ConstrainedLayoutEngine

    written = []
    for chart in charts:
        figure = Figure(figsize=(WIDTH / DOTS_PER_INCH, HEIGHT / DOTS_PER_INCH), dpi=DOTS_PER_INCH,
                        facecolor=SURFACE,
                        layout=ConstrainedLayoutEngine(w_pad=PADDING_INCHES, h_pad=PADDING_INCHES))
        FigureCanvasAgg(figure)
        if chart.draw(figure.add_subplot(), stats, averaged_steps):
            with replaced_atomically(directory / chart.file_name) as partial:
                figure.savefig(partial, format="png")
            written.append(directory / chart.file_name)
    return written
