import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from loralake.train import guard


def _engine(gradients: list[float]) -> SimpleNamespace:
    module = torch.nn.Linear(len(gradients), 1, bias=False)
    module.weight.grad = torch.tensor([gradients])
    return SimpleNamespace(module=module, global_steps=41)


def _set_gradients(engine: SimpleNamespace, gradients: list[float]) -> None:
    engine.module.weight.grad = torch.tensor([gradients])


def _guard(tmp_path: Path) -> guard.NanGuard:
    return guard.NanGuard(seed=7, events_dir=tmp_path / guard.EVENTS_DIR, recorder=guard.BatchRecorder({}))


def test_finite_gradients_pass_and_leave_no_record(tmp_path: Path) -> None:
    assert _guard(tmp_path).has_finite_gradients(_engine([0.5, -2.0]))
    assert not (tmp_path / guard.EVENTS_DIR).exists()


@pytest.mark.parametrize("bad", [float("nan"), float("inf")])
def test_a_nonfinite_gradient_is_recorded_with_its_step(tmp_path: Path, bad: float,
                                                        capsys: pytest.CaptureFixture[str]) -> None:
    assert not _guard(tmp_path).has_finite_gradients(_engine([0.5, bad]))
    (record,) = (tmp_path / guard.EVENTS_DIR).glob("*.json")
    report = json.loads(record.read_text(encoding="utf-8"))
    assert (report["step"], report["seed"], report["nonfinite_grad_params"], report["trainable_params"]) == (42, 7, 1, 1)
    assert report["nonfinite_grad_examples"] == ["weight"]
    assert f"{guard.LOG_PREFIX} skipped step 42" in capsys.readouterr().out


def test_a_finite_step_restarts_the_count_of_skipped_updates(tmp_path: Path) -> None:
    nan_guard, engine = _guard(tmp_path), _engine([float("nan")])
    for _ in range(guard.MAX_UPDATES_SKIPPED_IN_A_ROW - 1):
        nan_guard.has_finite_gradients(engine)
    assert nan_guard.updates_skipped_in_a_row == guard.MAX_UPDATES_SKIPPED_IN_A_ROW - 1
    _set_gradients(engine, [1.0])
    assert nan_guard.has_finite_gradients(engine)
    assert nan_guard.updates_skipped_in_a_row == 0


def test_training_stops_after_too_many_skipped_updates_in_a_row(tmp_path: Path,
                                                                monkeypatch: pytest.MonkeyPatch) -> None:
    exit_codes: list[int] = []
    monkeypatch.setattr(guard.os, "_exit", exit_codes.append)
    nan_guard, engine = _guard(tmp_path), _engine([float("nan")])
    for _ in range(guard.MAX_UPDATES_SKIPPED_IN_A_ROW - 1):
        nan_guard.has_finite_gradients(engine)
    assert exit_codes == []
    nan_guard.has_finite_gradients(engine)
    assert exit_codes == [guard.NAN_EXIT_CODE]


def test_a_skipped_update_changes_neither_weights_nor_optimizer_state_but_advances_the_schedule() -> None:
    weight = torch.nn.Parameter(torch.ones(3))
    optimizer = torch.optim.AdamW([weight], lr=0.1, weight_decay=0.1)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: 1 / (step + 1))

    def model_step() -> None:
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()

    weight.grad = torch.ones(3)
    model_step()
    weight_before, lr_before = weight.detach().clone(), scheduler.get_last_lr()
    momentum_before = optimizer.state[weight]["exp_avg"].clone()
    step_of_optimizer = optimizer.step

    weight.grad = torch.full((3,), float("nan"))
    with guard.without_optimizer_update(optimizer):
        model_step()
    assert torch.equal(weight, weight_before)
    assert torch.equal(optimizer.state[weight]["exp_avg"], momentum_before)
    assert weight.grad is None
    assert scheduler.get_last_lr() != lr_before
    assert optimizer.step == step_of_optimizer

    weight.grad = torch.ones(3)
    model_step()
    assert not torch.equal(weight, weight_before)
    assert torch.isfinite(weight).all()


def test_an_optimizer_without_a_wrapped_step_gets_its_own_step_back() -> None:
    optimizer = torch.optim.SGD([torch.nn.Parameter(torch.ones(1))], lr=0.1)
    with guard.without_optimizer_update(optimizer):
        assert "step" in vars(optimizer)
    assert "step" not in vars(optimizer)
