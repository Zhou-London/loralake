import math

from ..visual.stats import StepStats
from .logparse import GuardStepLogged, LogEvent, StepFinished, UpdateSkipped

# 每一步记下的指标，也就是 stats.csv 的列；预设 visual.charts 里可以写其中任何一个。
# 要多记一个指标：在 logparse 里把它从日志解析出来，在这里加上名字，在 StepMetricsFromLog 里填进去
EPOCH = "epoch"
LOSS = "loss"
GRAD_NORM = "grad_norm"
SKIPPED = "skipped"
METRICS = (EPOCH, LOSS, GRAD_NORM, SKIPPED)


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


class StepMetricsFromLog:
    def __init__(self, stats: StepStats) -> None:
        self.stats = stats
        self._epoch = stats.last(EPOCH)
        self._grad_norm: float | None = None
        self._skipped = False

    def handle(self, event: LogEvent | None) -> None:
        # guard.py 在更新权重之前写下这一步的梯度范数和有没有跳过，DeepSpeed 在这一步结束后才报 loss
        match event:
            case GuardStepLogged(epoch, grad_norm):
                self._epoch = self._epoch if epoch is None else epoch
                self._grad_norm = _number(grad_norm)
            case UpdateSkipped():
                self._skipped = True
            case StepFinished(step, loss):
                loss_value = _number(loss)
                self.stats.record(step, {EPOCH: self._epoch, LOSS: math.nan if loss_value is None else loss_value,
                                         GRAD_NORM: self._grad_norm, SKIPPED: float(self._skipped)})
                self._grad_norm, self._skipped = None, False
