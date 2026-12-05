import pytest
from typer.testing import CliRunner

from loralake.cli import USAGE_ERROR_EXIT_CODE, app

runner = CliRunner(env={"COLUMNS": "200"})


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert result.exit_code == 0
    assert "--download" in result.output


@pytest.mark.parametrize(("arguments", "complaint"), [
    (["-t", "a", "-d", "b"], "--download 和 --train 不能同时使用"),
    (["stray"], "需要 --search"),
    (["-r", "some_run", "--rank", "4", "--lr", "1e-4", "-c", "default"], "不能再指定 --config, --rank, --lr"),
    (["-t", "some_dataset", "--resolutions", "512,big"], "--resolutions 应为逗号分隔的整数（现在是 512,big）"),
])
def test_usage_mistakes_are_explained_without_a_traceback(arguments: list[str], complaint: str) -> None:
    result = runner.invoke(app, arguments)
    assert result.exit_code == USAGE_ERROR_EXIT_CODE
    assert complaint in result.output
    assert "Traceback" not in result.output


def test_the_attention_backend_can_be_changed_when_resuming() -> None:
    result = runner.invoke(app, ["-r", "no_such_run_anywhere", "--attention-backend", "flash"])
    assert result.exit_code == 1
    assert "不能再指定" not in result.output


def test_failures_are_reported_in_one_line() -> None:
    result = runner.invoke(app, ["-p", "no_such_dataset_anywhere"])
    assert result.exit_code == 1
    assert "no_such_dataset_anywhere" in result.output
    assert "Traceback" not in result.output
