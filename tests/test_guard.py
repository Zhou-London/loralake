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


def _recorder_of(dataset_dir: Path, captions: dict[str, str]) -> guard.BatchRecorder:
    dataset_dir.mkdir()
    for image, caption in captions.items():
        (dataset_dir / f"{image}.txt").write_text(caption, encoding="utf-8")
    dataset_config = dataset_dir / "dataset.toml"
    dataset_config.write_text(f'[[directory]]\npath = "{dataset_dir.as_posix()}"\n', encoding="utf-8")
    return guard.BatchRecorder(guard._image_names_by_tags({"dataset": str(dataset_config)}))


def _batch_in_training(recorder: guard.BatchRecorder, batch: guard.Batch, timesteps: list[float]) -> None:
    features = (torch.zeros(len(timesteps), 2), torch.tensor(timesteps))
    recorder.remember(features, batch)
    recorder.current = (features, ())


def test_each_step_is_logged_with_the_timestep_and_image_of_every_sample(tmp_path: Path,
                                                                         capsys: pytest.CaptureFixture[str]) -> None:
    recorder = guard.BatchRecorder({})
    _batch_in_training(recorder, {"caption": ["solo, 1girl", "", "hat"],
                                  "image_spec": [(None, "/data/danbooru_12.webp"), (None, None),
                                                 ("images.tar", "sub/danbooru_7.png")]}, [0.228, 0.5714, 0.9])
    nan_guard = guard.NanGuard(seed=7, events_dir=tmp_path / guard.EVENTS_DIR, recorder=recorder)
    engine = _engine([3.0, 4.0])
    assert nan_guard.has_finite_gradients(engine)
    (step_line,) = capsys.readouterr().out.splitlines()
    assert step_line.startswith(f"{guard.LOG_PREFIX} step 42 loss nan grad_norm 5 ")
    assert step_line.endswith(" t 0.228,0.571,0.900 images danbooru_12,uncond,danbooru_7")

    _set_gradients(engine, [3.0, float("nan")])
    assert not nan_guard.has_finite_gradients(engine)
    (record,) = (tmp_path / guard.EVENTS_DIR).glob("*.json")
    report = json.loads(record.read_text(encoding="utf-8"))
    assert report["images"] == ["danbooru_12", "uncond", "danbooru_7"]
    assert report["t"] == pytest.approx([0.228, 0.5714, 0.9])


def test_the_step_size_an_optimizer_estimates_is_logged_before_the_timesteps(
        tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from pytorch_optimizer import Prodigy

    engine = _engine([3.0, 4.0])
    engine.optimizer = Prodigy(engine.module.parameters(), lr=1.0, d_coef=1.0)
    nan_guard = _guard(tmp_path)
    assert nan_guard.has_finite_gradients(engine)
    (step_line,) = capsys.readouterr().out.splitlines()
    assert " lora_max " in step_line and step_line.endswith(" d 1e-06 t nan images ")

    engine.optimizer = torch.optim.AdamW(engine.module.parameters())
    assert nan_guard.has_finite_gradients(engine)
    assert " d " not in capsys.readouterr().out


def test_an_image_the_batch_does_not_name_is_found_by_its_tags_in_whatever_order(tmp_path: Path) -> None:
    recorder = _recorder_of(tmp_path / "anima", {"danbooru_1": "1girl, solo, long hair\n", "danbooru_2": "1girl, hat"})
    captions = ["long hair, 1girl, solo", "hat, 1girl", "1girl, solo, long hair", "", "1girl, solo, " + "tag, " * 20]
    assert recorder.image_names({"captions": captions}) == [
        "danbooru_1", "danbooru_2", "danbooru_1", "uncond", "1girl, solo, tag, tag, tag, ta"]
    assert recorder.image_names({"captions": captions[:2], "image_files": [None]}) == ["danbooru_1", "danbooru_2"]
    assert recorder.image_names({}) == []


@pytest.mark.parametrize("image_spec", [None, [], [("only one item",)], 3])
def test_a_batch_that_does_not_say_which_images_it_holds_still_has_its_timesteps_recorded(
        image_spec: object) -> None:
    recorder = guard.BatchRecorder({})
    _batch_in_training(recorder, {"caption": ["hat"], "image_spec": image_spec}, [0.25])  # type: ignore[typeddict-item]
    assert recorder.current_info().get("t") == [0.25]
    assert recorder.image_names(recorder.current_info()) == ["hat"]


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
