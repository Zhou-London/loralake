import math
from collections.abc import Callable, Iterable
from pathlib import Path

import pytest
from rich.console import Console

from loralake.core.buckets import BucketPlan
from loralake.core.errors import ExitCode
from loralake.train import diffpipe, session
from loralake.train.layout import RunLayout
from loralake.train.logparse import LogEvent, parse_line
from loralake.train.metrics import (EPOCH, GRAD_NORM, LOSS, METRICS, PRODIGY_D, SKIPPED, TIMESTEP, StepMetricsFromLog,
                                    chart_of)
from loralake.train.progress import TrainingProgress
from loralake.train.settings import GRADIENT_CLIPPING, TrainSettings
from loralake.visual.charts import Limit, MetricOverSteps
from loralake.visual.settings import VisualSettings, check_visual_settings
from loralake.visual.stats import StepStats

BUCKETS = BucketPlan(aspect_ratios=(1.0,), images=(8,), batch_size=4, dropped=0, mean_crop=0.0)
END_OF_FILE = 10**9


def _step_lines(step: int, loss: str, grad_norm: str = "0.5", epoch: int = 1, skipped: bool = False,
                timesteps: str = "0.250,0.750", step_size_estimate: str | None = None) -> list[str]:
    step_size = f"d {step_size_estimate} " if step_size_estimate else ""
    before_the_update = [f"[loralake] step {step} epoch {epoch} loss {loss} grad_norm {grad_norm} lora_max 0.2 "
                         f"{step_size}t {timesteps} images danbooru_1,uncond"]
    if skipped:
        before_the_update.append(f"[loralake] skipped step {step} (1/448 LoRA param(s) had non-finite grad; weights not updated)")
    return [*before_the_update, f"steps: {step} loss: {loss} iter time (s): 1.000 samples/sec: 4.000"]


def _recorded(lines: Iterable[str], stats: StepStats | None = None) -> StepStats:
    stats = StepStats() if stats is None else stats
    metrics = StepMetricsFromLog(stats)
    for line in lines:
        metrics.handle(parse_line(line))
    return stats


def _values_at(stats: StepStats, row: int) -> dict[str, float]:
    return {metric: float(stats.series(metric)[row]) for metric in stats.metrics}


def test_every_step_is_recorded_with_what_the_guard_logged_before_it() -> None:
    stats = _recorded([*_step_lines(1, "0.1234", grad_norm="0.25", timesteps="0.228,0.571,0.301,0.402"),
                       *_step_lines(2, "0.2", grad_norm="nan", epoch=2, skipped=True, timesteps="nan"),
                       *_step_lines(3, "0.3", epoch=2)])
    assert (stats.steps, stats.metrics) == ([1, 2, 3], (EPOCH, LOSS, GRAD_NORM, TIMESTEP, SKIPPED))
    assert _values_at(stats, 0) == {EPOCH: 1, LOSS: 0.1234, GRAD_NORM: 0.25, TIMESTEP: 0.3755, SKIPPED: 0}
    assert (_values_at(stats, 1)[EPOCH], _values_at(stats, 1)[SKIPPED]) == (2, 1)
    assert math.isnan(_values_at(stats, 1)[GRAD_NORM]) and math.isnan(_values_at(stats, 1)[TIMESTEP])
    assert _values_at(stats, 2) == {EPOCH: 2, LOSS: 0.3, GRAD_NORM: 0.5, TIMESTEP: 0.5, SKIPPED: 0}


def test_the_step_size_an_optimizer_estimates_is_recorded_only_when_it_logs_one() -> None:
    stats = _recorded([*_step_lines(1, "0.3", step_size_estimate="1e-06"),
                       *_step_lines(2, "0.2", step_size_estimate="0.0001234"), *_step_lines(3, "0.1")])
    assert stats.metrics == METRICS
    assert list(stats.series(PRODIGY_D)[:2]) == [1e-06, 0.0001234] and math.isnan(stats.series(PRODIGY_D)[2])
    assert (_values_at(stats, 1)[TIMESTEP], _values_at(stats, 1)[GRAD_NORM]) == (0.5, 0.5)
    assert chart_of(PRODIGY_D) == MetricOverSteps(PRODIGY_D, log_scale=True)


@pytest.mark.parametrize("timesteps", ["nan", "0.100-0.900", "0.2,inf", ""])
def test_a_step_whose_timesteps_cannot_all_be_read_has_no_mean_timestep(timesteps: str) -> None:
    stats = _recorded(_step_lines(1, "0.1", timesteps=timesteps))
    assert math.isnan(_values_at(stats, 0)[TIMESTEP]) and _values_at(stats, 0)[GRAD_NORM] == 0.5


def test_every_metric_has_a_chart_and_the_gradient_norm_is_drawn_against_the_clipping_threshold() -> None:
    check_visual_settings(VisualSettings(), METRICS)
    assert VisualSettings().charts == (LOSS, GRAD_NORM, PRODIGY_D)
    assert [chart_of(metric).file_name for metric in METRICS] == [f"{metric}.png" for metric in METRICS]
    assert chart_of(LOSS) == MetricOverSteps(LOSS)
    assert chart_of(GRAD_NORM) == MetricOverSteps(GRAD_NORM, log_scale=True,
                                                  limit=Limit(GRADIENT_CLIPPING, "gradient clipping"))


def test_a_resumed_training_continues_the_statistics_from_the_step_it_resumes_at(tmp_path: Path) -> None:
    data_file = tmp_path / "stats.csv"
    _recorded(line for step in range(1, 6) for line in _step_lines(step, f"0.{step}", epoch=3)).write(data_file)
    resumed = _recorded(["steps: 4 loss: 0.9"], StepStats.read(data_file, up_to_step=3))
    assert (resumed.steps, list(resumed.series(LOSS))) == ([1, 2, 3, 4], [0.1, 0.2, 0.3, 0.9])
    assert resumed.last(EPOCH) == 3


def test_the_progress_bar_shows_the_loss_averaged_over_the_steps_the_visual_settings_ask_for() -> None:
    stats = StepStats()
    metrics = StepMetricsFromLog(stats)
    visual = VisualSettings(average_fraction=0, average_min_steps=2)
    display = TrainingProgress(Console(quiet=True), BUCKETS, 100, stats, visual)
    with display:
        for line in (*_step_lines(1, "0.9"), *_step_lines(2, "0.2"), *_step_lines(3, "0.4")):
            event = parse_line(line)
            metrics.handle(event)
            display.handle(event)
        assert "loss(2) 0.3000" in display._training_status()
        assert " d " not in display._training_status()
        display.handle(parse_line(_step_lines(4, "0.4", step_size_estimate="0.0001234")[0]))
        assert display._training_status().endswith("grad 0.5 · d 0.0001234")


def test_the_statistics_written_at_a_save_end_at_the_saved_step_and_the_rest_follows_when_training_stops(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = RunLayout(tmp_path)
    steps_recorded_at_each_save = []

    def train(layout: RunLayout, resume_from: object, keep_existing_log: bool,
              on_event: Callable[[LogEvent | None], None]) -> int:
        for line in (*_step_lines(1, "0.1"), *_step_lines(2, "0.2"), "Saving model to directory step2",
                     *_step_lines(3, "0.3")):
            on_event(parse_line(line))
        return ExitCode.OK

    def on_saved(label: str) -> None:
        steps_recorded_at_each_save.append(StepStats.read(layout.step_stats, END_OF_FILE).steps)
        assert (tmp_path / "loss.png").exists() and (tmp_path / "grad_norm.png").exists()

    monkeypatch.setattr(diffpipe, "run_training", train)
    assert session._run_once(layout, TrainSettings(), VisualSettings(), BUCKETS, None, False, on_saved) == ExitCode.OK
    assert steps_recorded_at_each_save == [[1, 2]]
    assert StepStats.read(layout.step_stats, END_OF_FILE).steps == [1, 2, 3]
