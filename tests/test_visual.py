import csv
import math
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pytest
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from PIL import Image, ImageColor

from loralake.visual.charts import AVERAGE_LINE, HEIGHT, WIDTH, Limit, MetricOverSteps, write_charts
from loralake.visual.settings import VisualSettings, VisualSettingsError, check_visual_settings
from loralake.visual.stats import StepStats, trailing_mean

RECORDED_METRICS = ("loss", "grad_norm", "prodigy_d")


def _stats_with(losses: Iterable[float], metric: str = "loss") -> StepStats:
    stats = StepStats()
    for step, loss in enumerate(losses, start=1):
        stats.record(step, {metric: loss})
    return stats


def _rows(data_file: Path) -> list[list[str]]:
    with data_file.open(encoding="utf-8", newline="") as file:
        return list(csv.reader(file))


def test_every_metric_recorded_becomes_a_column_and_steps_without_it_are_left_blank(tmp_path: Path) -> None:
    stats = StepStats()
    stats.record(1, {"loss": 0.1234, "epoch": 1})
    stats.record(2, {"loss": math.nan, "epoch": 1, "grad_norm": 0.5})
    stats.record(3, {"loss": 0.3, "epoch": None, "grad_norm": 2})
    stats.write(tmp_path / "stats.csv")
    assert _rows(tmp_path / "stats.csv") == [["step", "loss", "epoch", "grad_norm"], ["1", "0.1234", "1", ""],
                                             ["2", "nan", "1", "0.5"], ["3", "0.3", "", "2"]]
    assert stats.metrics == ("loss", "epoch", "grad_norm")
    assert (stats.last("epoch"), stats.last("grad_norm"), stats.last("never recorded")) == (1, 2, None)
    np.testing.assert_array_equal(stats.series("grad_norm"), [math.nan, 0.5, 2.0])
    np.testing.assert_array_equal(stats.series("never recorded"), [math.nan] * 3)


def test_statistics_read_back_end_at_the_step_asked_for(tmp_path: Path) -> None:
    stats = StepStats()
    for step in range(1, 6):
        stats.record(step, {"loss": step / 10, "grad_norm": None if step == 2 else 0.5})
    stats.write(tmp_path / "stats.csv")

    read = StepStats.read(tmp_path / "stats.csv", up_to_step=3)
    assert (read.steps, read.metrics) == ([1, 2, 3], ("loss", "grad_norm"))
    np.testing.assert_array_equal(read.series("grad_norm"), [0.5, math.nan, 0.5])
    read.record(4, {"loss": 0.9, "lora_max": 0.2})
    read.write(tmp_path / "stats.csv")
    assert _rows(tmp_path / "stats.csv")[-2:] == [["3", "0.3", "0.5", ""], ["4", "0.9", "", "0.2"]]


def test_statistics_that_cannot_be_read_start_empty(tmp_path: Path) -> None:
    assert len(StepStats.read(tmp_path / "stats.csv", up_to_step=400)) == 0
    (tmp_path / "stats.csv").write_text("not,the,columns\n1,2,3\n", encoding="utf-8")
    assert len(StepStats.read(tmp_path / "stats.csv", up_to_step=400)) == 0


def test_the_mean_covers_only_the_most_recent_steps_and_leaves_out_what_is_not_a_number() -> None:
    assert StepStats().recent_mean("loss", 10) is None
    assert _stats_with([0.1, 0.3]).recent_mean("loss", 10) == pytest.approx(0.2)
    stats = _stats_with([9.0, 0.2, 0.2, math.nan])
    assert stats.recent_mean("loss", 3) == pytest.approx(0.2)
    assert stats.recent_mean("grad_norm", 3) is None
    np.testing.assert_allclose(trailing_mean(stats.series("loss"), 3), [9.0, 4.6, 9.4 / 3, 0.2])
    np.testing.assert_array_equal(trailing_mean(np.array([math.nan, math.nan, 1.0]), 1), [math.nan, math.nan, 1.0])


@pytest.mark.parametrize(("settings", "recorded_steps", "averaged_steps"), [
    (VisualSettings(), 0, 0), (VisualSettings(), 3, 3), (VisualSettings(), 99, 10), (VisualSettings(), 200, 20),
    (VisualSettings(), 2000, 200), (VisualSettings(), 20_000, 2000),
    (VisualSettings(average_fraction=0.25), 1000, 250), (VisualSettings(average_min_steps=300), 1000, 300),
    (VisualSettings(average_fraction=0, average_min_steps=50), 1000, 50),
    (VisualSettings(average_fraction=1), 1000, 1000), (VisualSettings(average_min_steps=5000), 1000, 1000)])
def test_more_steps_are_averaged_the_longer_the_training_has_run_unless_set_otherwise(
        settings: VisualSettings, recorded_steps: int, averaged_steps: int) -> None:
    assert settings.averaged_steps(recorded_steps) == averaged_steps


@pytest.mark.parametrize(("settings", "complaint"), [
    (VisualSettings(charts=("loss", "lr")), r"unknown metric in charts: lr \(available: loss, grad_norm, prodigy_d\)"),
    (VisualSettings(average_fraction=1.5), r"average_fraction must be within 0\.\.1 \(got 1\.5\)"),
    (VisualSettings(average_fraction=-0.1), r"average_fraction must be within 0\.\.1 \(got -0\.1\)"),
    (VisualSettings(average_min_steps=0), r"average_min_steps must be >= 1 \(got 0\)"),
])
def test_visual_settings_that_make_no_sense_are_rejected(settings: VisualSettings, complaint: str) -> None:
    with pytest.raises(VisualSettingsError, match=complaint):
        check_visual_settings(settings, RECORDED_METRICS)


def test_default_visual_settings_are_valid_and_no_chart_is_also_fine() -> None:
    check_visual_settings(VisualSettings(), RECORDED_METRICS)
    check_visual_settings(VisualSettings(charts=()), RECORDED_METRICS)


@pytest.mark.parametrize("losses", [[0.2], [0.2, 0.2, 0.2], [0.3, math.nan, 0.1, 0.25, 0.15, 5.0, 0.2] * 40])
def test_a_chart_is_an_image_with_the_average_drawn_on_it(tmp_path: Path, losses: list[float]) -> None:
    stats = _stats_with(losses)
    assert write_charts([MetricOverSteps("loss")], stats, 10, tmp_path) == [tmp_path / "loss.png"]
    with Image.open(tmp_path / "loss.png") as chart:
        assert (chart.format, chart.size) == ("PNG", (WIDTH, HEIGHT))
        colours = {colour for _, colour in chart.convert("RGB").getcolors(WIDTH * HEIGHT) or []}
        assert ImageColor.getrgb(AVERAGE_LINE) in colours
    assert list(tmp_path.iterdir()) == [tmp_path / "loss.png"]


def _drawn(chart: MetricOverSteps, values: Iterable[float]) -> Axes:
    axes = Figure().add_subplot()
    assert chart.draw(axes, _stats_with(values, chart.metric), 10)
    return axes


def test_on_a_log_scale_every_step_is_inside_the_chart_and_what_cannot_be_drawn_is_left_out() -> None:
    chart = MetricOverSteps("grad_norm", log_scale=True)
    axes = _drawn(chart, [0.05, 0.03, 0.0, -1.0, math.nan, math.inf, 0.04] * 20 + [0.7])
    low, high = axes.get_ylim()
    assert 0.02 < low < 0.03 and 0.7 < high < 1
    assert {0.05, 0.1, 0.2, 0.5} <= set(axes.get_yticks())
    axes = _drawn(chart, [1e-6, 1e-2, 30.0])
    low, high = axes.get_ylim()
    assert low < 1e-6 and high > 30 and 2e-6 not in axes.get_yticks()
    for values in ([0.5], [0.5, 0.5, 0.5]):
        low, high = _drawn(chart, values).get_ylim()
        assert 0 < low < 0.5 < high
    assert _drawn(MetricOverSteps("grad_norm"), [0.05] * 99 + [0.7]).get_ylim()[1] < 0.7


@pytest.mark.parametrize(("log_scale", "values", "drawn"), [
    (True, [0.05, 0.2, 0.7], True), (True, [0.5, 3.0, 0.8], True), (True, [0.001, 0.002, 0.09], False),
    (False, [0.5, 3.0, 0.8], True), (False, [0.05, 0.2, 0.7], False)])
def test_a_limit_is_drawn_when_the_values_come_near_it(log_scale: bool, values: list[float], drawn: bool) -> None:
    axes = _drawn(MetricOverSteps("grad_norm", log_scale=log_scale, limit=Limit(1.0, "gradient clipping")), values)
    low, high = axes.get_ylim()
    assert (low <= 1.0 <= high) == drawn
    assert ("gradient clipping" in [line.get_label() for line in axes.get_lines()]) == drawn


def test_every_chart_asked_for_gets_its_own_file_unless_it_has_no_numbers_to_draw(tmp_path: Path) -> None:
    stats = StepStats()
    for step in range(1, 30):
        stats.record(step, {"loss": 0.1 + step / 100, "grad_norm": 0.5, "lora_max": math.nan, "skipped": 0})
    charts = [MetricOverSteps("loss"), MetricOverSteps("grad_norm", log_scale=True), MetricOverSteps("lora_max"),
              MetricOverSteps("skipped", log_scale=True), MetricOverSteps("never recorded")]
    assert write_charts(charts, stats, 5, tmp_path) == [tmp_path / "loss.png", tmp_path / "grad_norm.png"]
    assert sorted(file.name for file in tmp_path.iterdir()) == ["grad_norm.png", "loss.png"]
