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
TITLE_SIZE, LABEL_SIZE = 18, 13
AVERAGE_LINE_WIDTH, EACH_STEP_LINE_WIDTH = 2.0, 0.7
# 单步的值（比如 loss）主要随抽到的时间步跳动，纵轴只包住中间这一段，才看得清均值的走向；跳出去的部分画到图框为止
SHOWN_QUANTILES_OF_EACH_STEP = (0.05, 0.95)
MARGIN_SHARE_OF_VALUE_RANGE = 0.05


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


def _value_range(values: npt.NDArray[np.float64], averages: npt.NDArray[np.float64]) -> tuple[float, float]:
    low_quantile, high_quantile = np.nanquantile(values, SHOWN_QUANTILES_OF_EACH_STEP)
    low = min(float(low_quantile), float(np.nanmin(averages)))
    high = max(float(high_quantile), float(np.nanmax(averages)))
    margin = (high - low) * MARGIN_SHARE_OF_VALUE_RANGE or abs(high) * MARGIN_SHARE_OF_VALUE_RANGE or 1e-6
    return low - margin, high + margin


# 一个指标随步数的变化：浅色是每一步的值，深色是最近若干步的平均
@dataclass(frozen=True)
class MetricOverSteps:
    metric: str

    @property
    def file_name(self) -> str:
        return f"{self.metric}.png"

    def draw(self, axes: "Axes", stats: StepStats, averaged_steps: int) -> bool:
        values = stats.series(self.metric)
        values[~np.isfinite(values)] = np.nan
        if np.isnan(values).all():
            return False
        steps = np.array(stats.steps)
        averages = trailing_mean(values, averaged_steps)
        marker = "o" if len(steps) == 1 else None
        axes.plot(steps, values, color=EACH_STEP_LINE, linewidth=EACH_STEP_LINE_WIDTH, marker=marker,
                  label="each step")
        axes.plot(steps, averages, color=AVERAGE_LINE, linewidth=AVERAGE_LINE_WIDTH, marker=marker,
                  label=f"mean of last {averaged_steps:,} steps")
        axes.set_ylim(*_value_range(values, averages))
        if len(steps) > 1:
            axes.set_xlim(steps[0], steps[-1])
        _style(axes, self.metric)
        axes.legend(loc="lower right", bbox_to_anchor=(1, 1), ncols=2, frameon=False, fontsize=LABEL_SIZE,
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
