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
from loralake.train.metrics import EPOCH, GRAD_NORM, LOSS, METRICS, SKIPPED, StepMetricsFromLog
from loralake.train.progress import TrainingProgress
from loralake.train.settings import TrainSettings
from loralake.visual.settings import VisualSettings
from loralake.visual.stats import StepStats

BUCKETS = BucketPlan(aspect_ratios=(1.0,), images=(8,), batch_size=4, dropped=0, mean_crop=0.0)
END_OF_FILE = 10**9


def _step_lines(step: int, loss: str, grad_norm: str = "0.5", epoch: int = 1, skipped: bool = False) -> list[str]:
    before_the_update = [f"[loralake] step {step} epoch {epoch} loss {loss} grad_norm {grad_norm} lora_max 0.2"]
    if skipped:
        before_the_update.append(f"[loralake] skipped step {step}（1/448 个 LoRA 参数的梯度不是有限值，这一步不更新权重）")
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
    stats = _recorded([*_step_lines(1, "0.1234", grad_norm="0.25"),
                       *_step_lines(2, "0.2", grad_norm="nan", epoch=2, skipped=True),
                       *_step_lines(3, "0.3", epoch=2)])
    assert (stats.steps, stats.metrics) == ([1, 2, 3], METRICS)
    assert _values_at(stats, 0) == {EPOCH: 1, LOSS: 0.1234, GRAD_NORM: 0.25, SKIPPED: 0}
    assert (_values_at(stats, 1)[EPOCH], _values_at(stats, 1)[SKIPPED]) == (2, 1)
    assert math.isnan(_values_at(stats, 1)[GRAD_NORM])
    assert _values_at(stats, 2) == {EPOCH: 2, LOSS: 0.3, GRAD_NORM: 0.5, SKIPPED: 0}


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
        assert "近 2 步 loss 0.3000" in display._training_status()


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
    visual = VisualSettings(charts=(LOSS, GRAD_NORM))
    assert session._run_once(layout, TrainSettings(), visual, BUCKETS, None, False, on_saved) == ExitCode.OK
    assert steps_recorded_at_each_save == [[1, 2]]
    assert StepStats.read(layout.step_stats, END_OF_FILE).steps == [1, 2, 3]
