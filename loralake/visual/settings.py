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
        raise VisualSettingsError(f"charts 里的 {unknown[0]} 不是训练时记录的指标（可用: {', '.join(recorded_metrics)}）")
    if not 0 <= settings.average_fraction <= 1:
        raise VisualSettingsError(f"average_fraction 应在 0～1 之间（现在是 {settings.average_fraction:g}）")
    if settings.average_min_steps < 1:
        raise VisualSettingsError(f"average_min_steps 不能小于 1（现在是 {settings.average_min_steps}）")
