from pathlib import Path

import pytest
from typer.testing import CliRunner

from loralake.cli import USAGE_ERROR_EXIT_CODE, app

runner = CliRunner(env={"COLUMNS": "200"})


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "--download" in result.output


@pytest.mark.parametrize(("arguments", "complaint"), [
    (["-t", "a", "-d", "b"], "cannot combine --download and --train"),
    (["stray"], "expected one of --search"),
    (["-r", "some_run", "--name", "exp", "-c", "default"], "cannot pass --config, --name"),
])
def test_usage_mistakes_are_explained_without_a_traceback(arguments: list[str], complaint: str) -> None:
    result = runner.invoke(app, arguments)
    assert result.exit_code == USAGE_ERROR_EXIT_CODE
    assert complaint in result.output
    assert "Traceback" not in result.output


@pytest.mark.parametrize("removed_flag", [
    ["-t", "a", "--rank", "8"],
    ["-t", "a", "--lr", "1e-4"],
    ["-t", "a", "--max-steps", "500"],
    ["-t", "a", "--trigger", "miku"],
    ["-p", "a", "--remove-tags", "lowres"],
    ["--review", "a", "--include-images", "solo"],
    ["--review", "a", "--no-dedup"],
])
def test_preset_and_ui_options_are_no_longer_accepted_on_cli(removed_flag: list[str]) -> None:
    result = runner.invoke(app, removed_flag)
    assert result.exit_code == USAGE_ERROR_EXIT_CODE
    assert "Traceback" not in result.output


def test_the_attention_backend_can_be_changed_when_resuming() -> None:
    result = runner.invoke(app, ["-r", "no_such_run_anywhere", "--attention-backend", "flash"])
    assert result.exit_code == 1
    assert "cannot pass" not in result.output


def test_failures_are_reported_in_one_line() -> None:
    result = runner.invoke(app, ["-p", "no_such_dataset_anywhere"])
    assert result.exit_code == 1
    assert "no_such_dataset_anywhere" in result.output
    assert "Traceback" not in result.output


def test_act_help_prints_action_syntax() -> None:
    result = runner.invoke(app, ["--act", "anything", "help"])
    assert result.exit_code == 0
    assert "add-tag" in result.output
    assert "--tag-any" in result.output
