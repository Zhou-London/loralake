import math

from ..visual.charts import Limit, MetricOverSteps
from ..visual.stats import StepStats
from . import guard
from .logparse import GuardStepLogged, LogEvent, StepFinished, UpdateSkipped
from .settings import GRADIENT_CLIPPING

# 每一步记下的指标，也就是 stats.csv 的列；预设 visual.charts 里可以写其中任何一个。
# 要多记一个指标：在 logparse 里把它从日志解析出来，在这里加上名字，在 StepMetricsFromLog 里填进去
EPOCH = "epoch"
LOSS = "loss"
GRAD_NORM = "grad_norm"
# 这一步 batch 里各个样本时间步的平均。单步的 loss 和梯度范数主要随它变，有了它才能把这部分波动和训练的进展分开
TIMESTEP = "timestep"
SKIPPED = "skipped"
# Prodigy 估计的步长 d（实际的学习率是它乘上 optimizer.lr）。别的优化器没有这一列
PRODIGY_D = "prodigy_d"
METRICS = (EPOCH, LOSS, GRAD_NORM, TIMESTEP, SKIPPED, PRODIGY_D)
# 日志里每个时间步写到小数点后 3 位，平均多留一位就够了
TIMESTEP_DECIMALS = 4
# 画法和默认不一样的指标。梯度范数是裁剪之前的，偶尔的一步比平时大十倍以上，这些尖峰和它们离裁剪阈值多远正是要看的
# d 从 1e-6 起步，要涨几个数量级才到用得上的大小，线性纵轴上只看得见最后那一段
CHARTS = {GRAD_NORM: MetricOverSteps(GRAD_NORM, log_scale=True, limit=Limit(GRADIENT_CLIPPING, "gradient clipping")),
          PRODIGY_D: MetricOverSteps(PRODIGY_D, log_scale=True)}


def chart_of(metric: str) -> MetricOverSteps:
    return CHARTS.get(metric, MetricOverSteps(metric))


def _number(text: str) -> float | None:
    try:
        return float(text)
    except ValueError:
        return None


def _mean_timestep(timesteps: str) -> float | None:
    numbers = [_number(text) for text in timesteps.split(guard.SAMPLE_SEPARATOR)]
    finite = [number for number in numbers if number is not None and math.isfinite(number)]
    return round(sum(finite) / len(finite), TIMESTEP_DECIMALS) if finite and len(finite) == len(numbers) else None


class StepMetricsFromLog:
    def __init__(self, stats: StepStats) -> None:
        self.stats = stats
        self._epoch = stats.last(EPOCH)
        self._grad_norm: float | None = None
        self._timestep: float | None = None
        self._step_size_estimate: float | None = None
        self._skipped = False

    def handle(self, event: LogEvent | None) -> None:
        # guard.py 在更新权重之前写下这一步的梯度范数和有没有跳过，DeepSpeed 在这一步结束后才报 loss
        match event:
            case GuardStepLogged(epoch, grad_norm, timesteps, step_size_estimate):
                self._epoch = self._epoch if epoch is None else epoch
                self._grad_norm = _number(grad_norm)
                self._timestep = _mean_timestep(timesteps)
                self._step_size_estimate = None if step_size_estimate is None else _number(step_size_estimate)
            case UpdateSkipped():
                self._skipped = True
            case StepFinished(step, loss):
                loss_value = _number(loss)
                metrics = {EPOCH: self._epoch, LOSS: math.nan if loss_value is None else loss_value,
                           GRAD_NORM: self._grad_norm, TIMESTEP: self._timestep, SKIPPED: float(self._skipped)}
                if self._step_size_estimate is not None:
                    metrics[PRODIGY_D] = self._step_size_estimate
                self.stats.record(step, metrics)
                self._grad_norm, self._timestep, self._step_size_estimate, self._skipped = None, None, None, False
