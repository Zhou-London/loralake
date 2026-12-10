from collections.abc import Collection
from dataclasses import dataclass

from ..core.errors import LoralakeError


class VisualSettingsError(LoralakeError):
    pass


@dataclass(frozen=True)
class VisualSettings:
    charts: tuple[str, ...] = ("loss", "grad_norm", "prodigy_d")
    # 平均的窗口取已记录步数的这么一部分：短的训练不会被一个固定的大窗口抹平，长的训练也不会还像单步那样抖
    average_fraction: float = 0.1
    average_min_steps: int = 10

    def averaged_steps(self, recorded_steps: int) -> int:
        return min(recorded_steps, max(self.average_min_steps, round(recorded_steps * self.average_fraction)))


def check_visual_settings(settings: VisualSettings, recorded_metrics: Collection[str]) -> None:
    if unknown := [chart for chart in settings.charts if chart not in recorded_metrics]:
        raise VisualSettingsError(
            f"unknown metric in charts: {unknown[0]} (available: {', '.join(recorded_metrics)})"
        )
    if not 0 <= settings.average_fraction <= 1:
        raise VisualSettingsError(f"average_fraction must be within 0..1 (got {settings.average_fraction:g})")
    if settings.average_min_steps < 1:
        raise VisualSettingsError(f"average_min_steps must be >= 1 (got {settings.average_min_steps})")
