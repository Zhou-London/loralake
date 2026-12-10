import importlib.util
import json
import random
from collections import Counter
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from loralake.core.dataset import Record
from loralake.preprocess.strategies.anima import AnimaCaptionOptions, anima_caption, materialize_anima_view
from loralake.train import guard

DIFFUSION_PIPE_DIR = Path(__file__).resolve().parents[1] / "third_party" / "diffusion-pipe"


def _load_submodule_file(name: str, relative_path: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, DIFFUSION_PIPE_DIR / relative_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


shuffling = _load_submodule_file("diffpipe_shuffling", "utils/shuffling.py")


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


def test_reused_tensor_addresses_stay_recent_and_are_not_evicted_first() -> None:
    recorder = guard.BatchRecorder({})
    tensors = [torch.zeros(1, 2) for _ in range(guard.MAX_REMEMBERED_BATCHES + 1)]
    for i, tensor in enumerate(tensors[:guard.MAX_REMEMBERED_BATCHES]):
        recorder.remember((tensor, torch.tensor([i / 10])), {"caption": [f"tag_{i}"]})
    # 模拟分配器复用了最早那块内存：更新后应移到最近使用，再进来新 batch 时不应被挤掉
    recorder.remember((tensors[0], torch.tensor([0.99])), {"caption": ["reused"]})
    recorder.remember((tensors[-1], torch.tensor([0.5])), {"caption": ["newest"]})
    recorder.current = ((tensors[0], torch.tensor([0.99])), ())
    assert recorder.current_info().get("t") == pytest.approx([0.99])
    assert recorder.image_names(recorder.current_info()) == ["reused"]


def test_gradient_accumulation_microbatch_slices_still_resolve_to_the_full_step_batch() -> None:
    recorder = guard.BatchRecorder({})
    full_latents = torch.zeros(4, 2)
    timesteps = torch.tensor([0.1, 0.2, 0.3, 0.4])
    recorder.remember((full_latents, timesteps),
                      {"caption": ["a", "b", "c", "d"],
                       "image_spec": [(None, f"/v/danbooru_{i}.webp") for i in range(4)]})
    # split_batch 切出的最后一个微批在内存里有偏移（data_ptr != full_latents.data_ptr），但共享底层 storage
    _, second_microbatch = torch.split(full_latents, 2)
    assert second_microbatch.data_ptr() != full_latents.data_ptr()
    recorder.current = ((second_microbatch, timesteps[2:]), ())
    assert recorder.current_info().get("t") == pytest.approx([0.1, 0.2, 0.3, 0.4])
    assert recorder.image_names(recorder.current_info()) == [f"danbooru_{i}" for i in range(4)]


def test_caption_shuffling_and_tag_dropout_keep_trigger_and_structured_prefix_in_front(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "danbooru_1.webp").write_bytes(b"img")
    record = Record("danbooru", 1, "danbooru_1.webp", rating="general", created_at="2025-01-01",
                    tags={"meta": ["highres"], "character": ["elaina"], "copyright": ["majo_no_tabitabi"],
                          "artist": ["azure"], "general": ["1girl", "witch_hat", "long_hair", "blue_eyes", "smile"]})
    options = AnimaCaptionOptions(trigger="my_trigger")
    view_dir = tmp_path / "view"
    materialize_anima_view(dataset_dir, [record], view_dir, options)
    prefix_counts = shuffling.load_caption_prefixes(view_dir)
    caption = anima_caption(record, options)

    shuffled = shuffling.shuffle_captions([caption], count=6, prefix_counts=prefix_counts)
    expected_prefix = "my_trigger, highres, year 2025, safe, 1girl, elaina, majo no tabitabi, @azure"
    assert len(shuffled) == 6
    assert all(text.startswith(expected_prefix + ", ") for text in shuffled)
    tails = [text.removeprefix(expected_prefix + ", ").split(", ") for text in shuffled]
    assert all(sorted(tail) == ["blue eyes", "long hair", "smile", "witch hat"] for tail in tails)
    assert len({tuple(tail) for tail in tails}) > 1
    assert shuffled == shuffling.shuffle_captions([caption], count=6, prefix_counts=prefix_counts)

    # 在线 tag_dropout 只丢普通 tag，触发词与结构化前缀一个都不能丢
    rng = random.Random(0)
    dropped_variants = [
        shuffling.transform_caption(caption, prefix_counts[caption], shuffle=True, tag_dropout=0.5, rng=rng)
        for _ in range(20)
    ]
    assert all(text == expected_prefix or text.startswith(expected_prefix + ", ") for text in dropped_variants)
    assert any(len(text.split(", ")) < len(caption.split(", ")) for text in dropped_variants)


def test_protected_anchors_flow_through_anima_view_metadata_into_dynamic_tag_dropout(tmp_path: Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    (dataset_dir / "danbooru_1.webp").write_bytes(b"img")
    anchors_raw = ["simple_background", "white_background", "upper_body", "monochrome", "character_name", "english_text"]
    details_raw = [f"detail_tag_{i}" for i in range(40)]
    record = Record(
        "danbooru", 1, "danbooru_1.webp", rating="general", created_at="2025-01-01",
        tags={
            "character": ["elaina_(majo_no_tabitabi)"],
            "general": ["1girl", *anchors_raw, *details_raw],
        },
    )
    options = AnimaCaptionOptions(include_rating=False, include_year=False, include_artist=False)
    view_dir = tmp_path / "view"
    materialize_anima_view(dataset_dir, [record], view_dir, options)

    caption = (view_dir / "danbooru_1.txt").read_text(encoding="utf-8")
    prefix_counts = shuffling.load_caption_prefixes(view_dir)
    protected_by_caption = shuffling.load_caption_protected_tags(view_dir)

    head = ["1girl", "elaina (majo no tabitabi)"]
    anchors = [tag.replace("_", " ") for tag in anchors_raw]
    assert prefix_counts[caption] == len(head)
    assert protected_by_caption[caption] == frozenset(anchors)

    rng = random.Random(123)
    variants = [
        shuffling.transform_caption(
            caption,
            prefix_count=prefix_counts[caption],
            shuffle=True,
            tag_dropout=0.05,
            rng=rng,
            protected_tags=protected_by_caption[caption],
        )
        for _ in range(300)
    ]
    anchor_positions: set[tuple[int, ...]] = set()
    kept_detail_counts: list[int] = []
    for variant in variants:
        parts = variant.split(", ")
        assert parts[:len(head)] == head
        tail = parts[len(head):]
        for anchor in anchors:
            assert anchor in tail
        anchor_positions.add(tuple(tail.index(anchor) for anchor in anchors))
        kept_detail_counts.append(len(tail) - len(anchors))

    # 锚点词通过视图元数据传入后 0% 丢弃且照常洗牌，动态密度采样同时覆盖高密度细节与短提示词区间
    assert len(anchor_positions) > 10
    assert max(kept_detail_counts) >= 37
    assert min(kept_detail_counts) <= 20
    assert shuffling.transform_caption(caption, prefix_count=len(head), shuffle=False, tag_dropout=0.0) == caption


class _DummySizeBucketDataset:
    def __init__(self, images: int, captions_per_image: int, num_repeats: int) -> None:
        self.num_repeats = num_repeats
        self.iteration_order = {
            "latents_idx": [img for caption in range(captions_per_image) for img in range(images)]
        }
        self.entries = [(img, caption) for caption in range(captions_per_image) for img in range(images)]

    def __getitem__(self, index: int) -> tuple[int, int]:
        return self.entries[index]


class _DummyBucket:
    def __init__(self, ds: _DummySizeBucketDataset, global_batch_size: int) -> None:
        self.datasets = [ds]
        self.global_batch_size = global_batch_size
        total = len(ds.entries) * ds.num_repeats
        usable = (total // global_batch_size) * global_batch_size
        self.iteration_order = np.zeros((usable, 2), dtype=np.int64)

    def __len__(self) -> int:
        return len(self.iteration_order) // self.global_batch_size

    def __getitem__(self, batch_index: int) -> list[tuple[int, int]]:
        start = batch_index * self.global_batch_size
        end = start + self.global_batch_size
        return [self.datasets[int(ds_i)][int(entry_i)] for ds_i, entry_i in self.iteration_order[start:end]]


class _DummyDataset:
    def __init__(self, buckets: list[_DummyBucket], seed: int) -> None:
        self.buckets = buckets
        self.seed = seed
        self.iteration_order = [(b_i, j) for b_i, b in enumerate(buckets) for j in range(len(b))]

    def __len__(self) -> int:
        return len(self.iteration_order)

    def __getitem__(self, index: int | tuple[int, int]) -> tuple[int, list[tuple[int, int]]]:
        epoch, batch_index = index if isinstance(index, tuple) else (1, index)
        if getattr(self, "_shuffled_epoch", None) != epoch:
            shuffling.shuffle_dataset_for_epoch(self, self.seed, epoch)
        bucket_index, in_bucket = self.iteration_order[batch_index]
        return bucket_index, self.buckets[bucket_index][in_bucket]


def test_epoch_shuffling_forms_duplicate_free_batches_and_changes_every_epoch_with_persistent_workers() -> None:
    bucket_a = _DummyBucket(_DummySizeBucketDataset(images=10, captions_per_image=2, num_repeats=4),
                            global_batch_size=8)
    bucket_b = _DummyBucket(_DummySizeBucketDataset(images=12, captions_per_image=1, num_repeats=4),
                            global_batch_size=8)
    dataset = _DummyDataset([bucket_a, bucket_b], seed=42)
    holder = SimpleNamespace(dataset=dataset, epoch=1)
    loader: torch.utils.data.DataLoader[tuple[int, list[tuple[int, int]]]] = torch.utils.data.DataLoader(
        dataset,  # type: ignore[arg-type]
        batch_size=None,
        sampler=shuffling.EpochBatchSampler(holder, 0),
        num_workers=1,
        persistent_workers=True,
    )

    epoch_1 = list(loader)
    holder.epoch = 2
    epoch_2 = list(loader)
    assert len(epoch_1) == len(epoch_2) == 16
    assert epoch_1 != epoch_2

    # 10 张图 × 8 次 = 10 个 batch，每个 batch 的 8 张图都不重样，且每张图的 2 条 caption 各用 4 次
    batches_of_a = [[(int(img), int(cap)) for img, cap in items] for bucket_id, items in epoch_1 if int(bucket_id) == 0]
    assert len(batches_of_a) == 10
    assert all(len({img for img, _ in batch}) == 8 for batch in batches_of_a)
    assert len({frozenset(img for img, _ in batch) for batch in batches_of_a}) > 1
    pair_counts = Counter(pair for batch in batches_of_a for pair in batch)
    assert set(pair_counts.values()) == {4}

    # 续训跳过前 5 个 batch 时，剩下的与完整跑完第 2 个 epoch 的后半段逐批一致
    resumed: torch.utils.data.DataLoader[tuple[int, list[tuple[int, int]]]] = torch.utils.data.DataLoader(
        dataset,  # type: ignore[arg-type]
        batch_size=None,
        sampler=shuffling.EpochBatchSampler(holder, 5),
        num_workers=0,
    )
    assert list(resumed) == epoch_2[5:]


def test_seed_is_saved_once_and_reused_when_resuming(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(guard.SEED_ENV, raising=False)
    first = guard._choose_seed(tmp_path)
    assert guard._choose_seed(tmp_path) == first
    monkeypatch.setenv(guard.SEED_ENV, "12345")
    assert guard._choose_seed(tmp_path) == 12345


def test_preview_pause_only_holds_from_sample_start_step_before_max_steps(tmp_path: Path) -> None:
    immediate = guard.PreviewPause(tmp_path / guard.HOLD_FILE, timeout_seconds=60.0)
    assert immediate.should_pause(step=200, max_steps=1000)
    assert not immediate.should_pause(step=1000, max_steps=1000)

    delayed = guard.PreviewPause(tmp_path / guard.HOLD_FILE, timeout_seconds=60.0, sample_start_step=600)
    assert not delayed.should_pause(step=200, max_steps=1000)
    assert not delayed.should_pause(step=599, max_steps=1000)
    assert delayed.should_pause(step=600, max_steps=1000)
    assert delayed.should_pause(step=800, max_steps=1000)
    assert not delayed.should_pause(step=1000, max_steps=1000)


def test_empty_qwen_prompts_and_portrait_crop_and_ema_work_in_diffusion_pipe(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    monkeypatch.syspath_prepend(str(DIFFUSION_PIPE_DIR))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    import utils.saver as saver_util
    import models.base as base_model
    import models.cosmos_predict2 as cosmos_model

    transformers = pytest.importorskip("transformers")
    qwen_dir = DIFFUSION_PIPE_DIR / "configs" / "qwen3_06b"
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True)
    encoded = cosmos_model._tokenize(tokenizer, ["", "1girl, solo"])
    assert encoded.attention_mask[0, :4].tolist() == [1, 0, 0, 0]
    assert int(encoded.input_ids[0, 0]) == tokenizer.pad_token_id
    assert int(encoded.attention_mask[1].sum()) > 1

    # 竖图裁成方图时偏上取景（保留顶部红色区域，而不是正中裁掉头顶）
    portrait = Image.new("RGB", (64, 128), (0, 0, 255))
    portrait.paste((255, 0, 0), (0, 0, 64, 24))
    cropped = base_model.convert_crop_and_resize(portrait, (64, 64))
    assert cropped.size == (64, 64)
    assert cropped.getpixel((32, 2))[0] > 200

    # exclude_modules 支持按子串排除 adaln_modulation 下的 nn.Sequential 线性层
    block = torch.nn.Module()
    block.__class__ = type("Block", (torch.nn.Module,), {})
    block.self_attn = torch.nn.Linear(4, 4)
    block.adaln_modulation_self_attn = torch.nn.Sequential(torch.nn.SiLU(), torch.nn.Linear(4, 4))
    root = torch.nn.Module()
    root.blocks = torch.nn.ModuleList([block])
    dummy_pipeline = SimpleNamespace(adapter_target_modules=["Block"])
    targets = base_model.CommonPipeline.get_target_modules(dummy_pipeline, root, ["adaln_modulation"])
    assert targets == ["blocks.0.self_attn"]

    # ParameterEMA 在 CPU 维护 fp32 影子权重并支持保存/恢复
    param = torch.nn.Parameter(torch.zeros(3, dtype=torch.bfloat16))
    param.original_name = "blocks.0.lora_B.weight"  # type: ignore[attr-defined]
    ema = saver_util.ParameterEMA([param], decay=0.99)
    param.data.fill_(2.0)
    ema.update([param])
    assert float(ema.shadow["blocks.0.lora_B.weight"][0]) == pytest.approx(2.0 * (1.0 - 2.0 / 11.0), rel=1e-3)
    restored = saver_util.ParameterEMA([param], decay=0.99)
    restored.load_state_dict(ema.state_dict())
    assert torch.equal(restored.shadow["blocks.0.lora_B.weight"], ema.shadow["blocks.0.lora_B.weight"])


def test_dit_performance_optimizations_preserve_exact_outputs_and_lora_gradients(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import copy
    import sys

    monkeypatch.syspath_prepend(str(DIFFUSION_PIPE_DIR))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    import utils.sac as sac_util
    import utils.fused_lora as fused_lora_util
    import models.base as base_model
    import models.cosmos_predict2 as cosmos_model
    import models.cosmos_predict2_modeling as cosmos_modeling

    transformers = pytest.importorskip("transformers")
    qwen_dir = DIFFUSION_PIPE_DIR / "configs" / "qwen3_06b"
    tokenizer = transformers.AutoTokenizer.from_pretrained(str(qwen_dir), local_files_only=True)

    # 1. Dynamic 32-aligned padding + all-empty prompt batch safety (P1-1)
    dyn_short = cosmos_model._tokenize(tokenizer, ["", "1girl, solo"], pad_to_multiple_of=32)
    assert dyn_short.input_ids.shape == (2, 32)
    assert dyn_short.attention_mask[0, :4].tolist() == [1, 0, 0, 0]
    dyn_empty = cosmos_model._tokenize(tokenizer, ["", ""], pad_to_multiple_of=32)
    assert dyn_empty.input_ids.shape == (2, 32)
    assert dyn_empty.attention_mask[:, 0].tolist() == [1, 1]

    # 2. Precomputed RoPE (cos, sin) exact equivalence vs raw 4D freqs (P0-2)
    torch.manual_seed(7)
    q_sample = torch.randn(2, 16, 4, 16)
    freqs_4d = torch.randn(16, 1, 1, 16)
    rope_5d = cosmos_modeling.precompute_rope_cos_sin(freqs_4d, q_sample.dtype)
    out_4d = cosmos_modeling.apply_rotary_pos_emb(q_sample, freqs_4d, tensor_format="bshd")
    out_5d = cosmos_modeling.apply_rotary_pos_emb(q_sample, rope_5d, tensor_format="bshd")
    assert torch.allclose(out_4d, out_5d, atol=1e-6, rtol=1e-6)

    # 3. Fused QKV / KV / 3xAdaLN + Grouped LoRA + Trimmed Cross-Attn KV + Selective Checkpointing + FP8 (P0-1, P1-1, P1-3, P2)
    dit_ref = cosmos_modeling.MiniTrainDIT(
        max_img_h=64, max_img_w=64, max_frames=4, in_channels=16, out_channels=16,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=True,
        model_channels=64, num_blocks=2, num_heads=4, mlp_ratio=4.0,
        crossattn_emb_channels=64, pos_emb_cls="rope3d", use_adaln_lora=True, adaln_lora_dim=32,
        rope_enable_fps_modulation=False, use_llm_adapter=True,
    )
    for blk in dit_ref.blocks:
        blk.cross_attn.cross_attn_pad_to = 64

    class _BlockOnlyPipeline(base_model.CommonPipeline):  # type: ignore[misc]
        adapter_target_modules = ["Block"]

        def __init__(self) -> None:
            pass

    dit_fused = copy.deepcopy(dit_ref)
    dit_sac = copy.deepcopy(dit_ref)
    dit_fp8 = copy.deepcopy(dit_ref)
    lora_cfg = {
        "type": "lora", "rank": 8, "alpha": 8, "dropout": 0.0,
        "dtype": torch.float32, "exclude_modules": ["llm_adapter"],
    }
    for candidate in (dit_ref, dit_fused, dit_sac, dit_fp8):
        _BlockOnlyPipeline().configure_adapter(candidate, lora_cfg)

    with torch.no_grad():
        for name, param in dit_ref.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
        for candidate in (dit_fused, dit_sac, dit_fp8):
            candidate.load_state_dict(dit_ref.state_dict())

    fused_lora_util.fuse_cosmos_blocks(dit_fused, fp8_matmul=False)
    fused_lora_util.fuse_cosmos_blocks(dit_sac, fp8_matmul=False)
    fused_lora_util.fuse_cosmos_blocks(dit_fp8, fp8_matmul=True)

    # Zero duplicate base-weight storage in BF16/FP32 fusion, and zero BF16 retention in FP8 mode
    b0_fused = dit_fused.blocks[0]
    assert (
        b0_fused.self_attn.q_proj.base_layer.weight.untyped_storage().data_ptr()
        == b0_fused.self_attn._fused_qkv.fused_weight.untyped_storage().data_ptr()
    )
    assert dit_fp8.blocks[0].self_attn.q_proj.base_layer.weight.numel() == 0
    assert dit_fp8.blocks[0].mlp.layer1.base_layer.weight.numel() == 0

    # Ghost autograd pruning in InitialLayer + frozen LLMAdapterLayer (P0-2)
    dit_sac.llm_adapter.requires_grad_(False)
    init_layer = cosmos_model.InitialLayer(dit_sac, text_encoder=None, is_generic_llm=True, pipeline_stages=1)
    llm_layer = cosmos_model.LLMAdapterLayer(dit_sac.llm_adapter)
    tx_layers = [
        cosmos_model.TransformerLayer(blk, idx, SimpleNamespace(
            wait_for_block=lambda _i: None,
            submit_move_blocks_forward=lambda _i: None,
        ))
        for idx, blk in enumerate(dit_sac.blocks)
    ]
    final_layer = cosmos_model.FinalLayer(dit_sac)
    pipeline_layers = [init_layer, llm_layer, *tx_layers, final_layer]
    sac_util.wrap_layers_with_checkpointing(
        pipeline_layers, ["TransformerLayer"], sac_util.make_selective_checkpoint(), interval=1
    )

    x = torch.randn(2, 16, 1, 8, 8)
    t = torch.tensor([0.3, 0.7])
    ctx_full = torch.zeros(2, 64, 64)
    ctx_full[:, :16] = torch.randn(2, 16, 64)
    ctx_trim = ctx_full[:, :16].clone()
    pad_mask = torch.zeros(2, 1, 8, 8)

    out_ref = dit_ref(x, t, ctx_full, padding_mask=pad_mask)
    out_ref.square().mean().backward()

    out_fused = dit_fused(x, t, ctx_trim, padding_mask=pad_mask)
    out_fused.square().mean().backward()
    assert torch.allclose(out_ref, out_fused, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(dit_ref.named_parameters(), dit_fused.named_parameters()):
        if p1.requires_grad:
            assert n1 == n2 and p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), n1

    # Verify InitialLayer + LLMAdapterLayer ghost-autograd pruning & SAC selective checkpointing gradients
    src_hidden = torch.randn(2, 16, 1024)
    src_mask = torch.ones(2, 16, dtype=torch.long)
    t5_ids = torch.ones(2, 16, dtype=torch.long)
    t5_mask = torch.ones(2, 16, dtype=torch.long)
    init_out = init_layer((x, t, src_hidden, src_mask, t5_ids, t5_mask))
    assert init_out[0].requires_grad is True
    assert all(not tensor.requires_grad for tensor in init_out[1:] if torch.is_floating_point(tensor))
    llm_out = llm_layer(init_out)
    assert llm_out[2].requires_grad is False

    # Run SAC-wrapped TransformerLayers on the same `ctx_trim` to verify bit-exact SAC gradients
    dit_sac.zero_grad(set_to_none=True)
    x_emb, rope_raw, _ = dit_sac.prepare_embedded_sequence(x, fps=None, padding_mask=pad_mask)
    assert rope_raw is not None
    rope_5d_sac = cosmos_modeling.precompute_rope_cos_sin(rope_raw, x_emb.dtype)
    t_emb, adaln_lora = dit_sac.t_embedder(t.unsqueeze(1))
    t_emb = dit_sac.t_embedding_norm(t_emb)
    state = (x_emb.requires_grad_(True), t_emb, ctx_trim, rope_5d_sac, adaln_lora, t.unsqueeze(1))
    for layer in tx_layers:
        state = layer(state)
    out_sac = final_layer(state)
    out_sac.square().mean().backward()
    assert torch.allclose(out_ref, out_sac, atol=1e-5, rtol=1e-5)
    for (n1, p1), (n2, p2) in zip(dit_ref.named_parameters(), dit_sac.named_parameters()):
        if p1.requires_grad:
            assert n1 == n2 and p1.grad is not None and p2.grad is not None
            assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), n1

    # Verify Rowwise + Channelwise Scaled FP8 matmul forward & backward fidelity
    out_fp8 = dit_fp8(x, t, ctx_trim, padding_mask=pad_mask)
    out_fp8.square().mean().backward()
    assert float(torch.nn.functional.cosine_similarity(
        out_ref.detach().flatten(), out_fp8.detach().flatten(), dim=0
    )) > 0.999
    ref_grads = torch.cat([p.grad.flatten() for p in dit_ref.parameters() if p.requires_grad and p.grad is not None])
    fp8_grads = torch.cat([p.grad.flatten() for p in dit_fp8.parameters() if p.requires_grad and p.grad is not None])
    assert float(torch.nn.functional.cosine_similarity(ref_grads, fp8_grads, dim=0)) > 0.998

    # Regression: non-16-aligned M (e.g. 6x10 -> 3x5 = 15 tokens -> M=30) under torch.compile(dynamic=True) + SAC
    dit_fp8.zero_grad(set_to_none=True)
    x_odd = torch.randn(2, 16, 1, 6, 10)
    pad_odd = torch.zeros(2, 1, 6, 10)
    fp8_tx_layers = [
        cosmos_model.TransformerLayer(blk, idx, SimpleNamespace(
            wait_for_block=lambda _i: None,
            submit_move_blocks_forward=lambda _i: None,
        ))
        for idx, blk in enumerate(dit_fp8.blocks)
    ]
    sac_util.wrap_layers_with_checkpointing(
        fp8_tx_layers, ["TransformerLayer"], sac_util.make_selective_checkpoint(), interval=1
    )
    compiled_fp8_block = torch.compile(fp8_tx_layers[0], backend="aot_eager", dynamic=True)
    x_odd_emb, rope_odd_raw, _ = dit_fp8.prepare_embedded_sequence(x_odd, fps=None, padding_mask=pad_odd)
    assert rope_odd_raw is not None and (x_odd_emb.shape[0] * int(np.prod(x_odd_emb.shape[1:4]))) % 16 != 0
    rope_odd_5d = cosmos_modeling.precompute_rope_cos_sin(rope_odd_raw, x_odd_emb.dtype)
    t_emb_odd, adaln_odd = dit_fp8.t_embedder(t.unsqueeze(1))
    t_emb_odd = dit_fp8.t_embedding_norm(t_emb_odd)
    odd_state = (x_odd_emb.requires_grad_(True), t_emb_odd, ctx_trim, rope_odd_5d, adaln_odd, t.unsqueeze(1))
    odd_out_state = compiled_fp8_block(odd_state)
    odd_out_state[0].square().mean().backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in dit_fp8.blocks[0].parameters() if p.requires_grad)


def test_tag_boundary_safe_tokenization_and_preview_parentheses_alignment(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from loralake.presets import load_preset
    from loralake.train import preview
    from loralake.train.settings import TrainSettings

    monkeypatch.syspath_prepend(str(DIFFUSION_PIPE_DIR))
    monkeypatch.syspath_prepend(str(DIFFUSION_PIPE_DIR / "submodules" / "ComfyUI"))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    import models.cosmos_predict2 as cosmos_model
    from comfy.text_encoders.anima import AnimaTokenizer

    transformers = pytest.importorskip("transformers")
    qwen_tok = transformers.AutoTokenizer.from_pretrained(
        str(DIFFUSION_PIPE_DIR / "configs" / "qwen3_06b"), local_files_only=True
    )
    t5_tok = transformers.T5TokenizerFast(
        vocab_file=str(DIFFUSION_PIPE_DIR / "configs" / "t5_old" / "spiece.model"),
        tokenizer_file=str(DIFFUSION_PIPE_DIR / "configs" / "t5_old" / "tokenizer.json"),
    )

    # 1. 超出 512 T5 token（即使 Qwen3 尚未超 512）时按完整 tag 边界同步裁剪，绝不从半个 tag 中间劈断
    many_tags = ["1girl", "elaina (majo no tabitabi)", *(f"vertical-striped ornament {i}" for i in range(130))]
    overflow_caption = ", ".join(many_tags)
    assert len(t5_tok.encode(overflow_caption)) > 512
    short_caption = "1girl, elaina (majo no tabitabi), witch hat, smile"

    q_enc, t5_enc = cosmos_model._tokenize_aligned_pair(
        qwen_tok,
        t5_tok,
        ["", short_caption, overflow_caption],
        max_length=512,
        primary_pad_to_multiple_of=32,
        secondary_pad_to_multiple_of=128,
    )
    trimmed = cosmos_model._trim_caption_to_tag_boundary(overflow_caption, qwen_tok, t5_tok, max_length=512)
    trimmed_tags = trimmed.split(", ")
    assert trimmed_tags == many_tags[:len(trimmed_tags)]
    assert len(qwen_tok.encode(trimmed)) <= 512 and len(t5_tok.encode(trimmed)) <= 512
    q_active = int(q_enc.attention_mask[2].sum().item())
    t5_active = int(t5_enc.attention_mask[2].sum().item())
    assert q_enc.input_ids[2, :q_active].tolist() == qwen_tok.encode(trimmed)
    assert t5_enc.input_ids[2, :t5_active].tolist() == t5_tok.encode(trimmed)
    # 同批次中未超限与空提示词逐位不变
    assert q_enc.attention_mask[0, :4].tolist() == [1, 0, 0, 0]
    short_q_active = int(q_enc.attention_mask[1].sum().item())
    assert q_enc.input_ids[1, :short_q_active].tolist() == qwen_tok.encode(short_caption)

    # 2. ComfyUI 预览括号转义：字面括号/颜文字转义后与训练侧 Qwen3+T5 逐位一致，显式权重语法原样保留
    assert preview.escape_comfy_parentheses(
        "1girl, elaina (majo no tabitabi), (o)_(o), :), :(, fate \\(series\\), (chibi:1.4), ((masterpiece)), (solo)"
    ) == (
        "1girl, elaina \\(majo no tabitabi\\), \\(o\\)_\\(o\\), :\\), :\\(, fate \\(series\\), "
        "(chibi:1.4), ((masterpiece)), (solo)"
    )
    assert preview.escape_comfy_parentheses("1girl, (solo), elaina (majo no tabitabi)", allow_weights=False) == (
        "1girl, \\(solo\\), elaina \\(majo no tabitabi\\)"
    )

    comfy_tok = AnimaTokenizer()
    default_preset = load_preset("default")
    picked = preview.pick_prompts(default_preset.train, [])
    assert len(picked) == default_preset.train.sample_count
    for escaped_prompt in picked:
        raw_equivalent = escaped_prompt.replace("\\(", "(").replace("\\)", ")")
        comfy_out = comfy_tok.tokenize_with_weights(escaped_prompt)
        comfy_qwen_ids = [tok for tok, _ in comfy_out["qwen3_06b"][0]]
        comfy_t5_ids = [tok for tok, _ in comfy_out["t5xxl"][0]]
        comfy_t5_weights = [w for _, w in comfy_out["t5xxl"][0]]
        assert comfy_qwen_ids == qwen_tok.encode(raw_equivalent)
        assert comfy_t5_ids == t5_tok.encode(raw_equivalent)
        assert all(w == 1.0 for w in comfy_t5_weights)

    fallback_settings = TrainSettings(sample_count=1, sample_positive="very aesthetic, masterpiece, best quality")
    [fallback_picked] = preview.pick_prompts(fallback_settings, ["1girl, ame (uten cancel), :)"])
    assert fallback_picked == "very aesthetic, masterpiece, best quality, 1girl, ame \\(uten cancel\\), :\\)"


def test_ranked_selective_checkpoint_levels_save_top_n_ops_and_preserve_gradients(
        monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    import torch.utils.checkpoint as cp

    monkeypatch.syspath_prepend(str(DIFFUSION_PIPE_DIR))
    monkeypatch.delitem(sys.modules, "utils", raising=False)
    import utils.fused_lora as fused_lora_util
    import utils.sac as sac_util
    import models.base as base_model
    import models.cosmos_predict2 as cosmos_model
    import models.cosmos_predict2_modeling as cosmos_modeling

    assert sac_util.is_selective_checkpointing("selective")
    assert sac_util.parse_selective_checkpoint_level("selective") is None
    for level in range(1, 7):
        mode = f"selective:{level}"
        assert sac_util.is_selective_checkpointing(mode)
        assert sac_util.parse_selective_checkpoint_level(mode) == level
    for invalid in (False, True, "unsloth", "selective:0", "selective:7", "selective:abc"):
        assert not sac_util.is_selective_checkpointing(invalid)

    # Verify exact save decisions across the canonical Anima DiT block op sequence (D=2048, ctx=1024, d_ff=8192)
    mm = torch.ops.aten.mm.default
    sdpa = next(iter(sac_util._SDPA_OPS))
    dummy_m = 4
    block_ops: list[tuple[str, object, tuple[object, ...]]] = [
        ("adaln_stage1", mm, (torch.empty(dummy_m, 2048), torch.empty(2048, 768))),
        ("self_qkv", mm, (torch.empty(dummy_m, 2048), torch.empty(2048, 6144))),
        ("lora_qkv", mm, (torch.empty(dummy_m, 2048), torch.empty(2048, 96))),
        ("self_sdpa", sdpa, ()),
        ("self_out", mm, (torch.empty(dummy_m, 2048), torch.empty(2048, 2048))),
        ("cross_q", mm, (torch.empty(dummy_m, 2048), torch.empty(2048, 2048))),
        ("cross_kv", mm, (torch.empty(dummy_m, 1024), torch.empty(1024, 4096))),
        ("cross_sdpa", sdpa, ()),
        ("cross_out", mm, (torch.empty(dummy_m, 2048), torch.empty(2048, 2048))),
        ("mlp_l1", mm, (torch.empty(dummy_m, 2048), torch.empty(2048, 8192))),
        ("mlp_l2", mm, (torch.empty(dummy_m, 8192), torch.empty(8192, 2048))),
    ]
    expected_by_level: dict[int, set[str]] = {
        1: {"self_sdpa"},
        2: {"self_sdpa", "mlp_l2"},
        3: {"self_sdpa", "mlp_l2", "self_out"},
        4: {"self_sdpa", "mlp_l2", "self_out", "cross_kv", "cross_out"},
        5: {"self_sdpa", "mlp_l2", "self_out", "cross_kv", "cross_out", "cross_q"},
        6: {"self_sdpa", "mlp_l2", "self_out", "cross_kv", "cross_out", "cross_q", "self_qkv"},
    }
    for level, expected in expected_by_level.items():
        policy = sac_util._make_ranked_policy(level)
        saved = {
            name
            for name, op, args in block_ops
            if policy(None, op, *args) == cp.CheckpointPolicy.MUST_SAVE
        }
        assert saved == expected, f"level={level}"

    # Verify numerical gradient equivalence on a fused MiniTrainDIT block under ranked SAC
    torch.manual_seed(11)
    dit_ref = cosmos_modeling.MiniTrainDIT(
        max_img_h=64, max_img_w=64, max_frames=4, in_channels=16, out_channels=16,
        patch_spatial=2, patch_temporal=1, concat_padding_mask=True,
        model_channels=64, num_blocks=1, num_heads=4, mlp_ratio=4.0,
        crossattn_emb_channels=64, pos_emb_cls="rope3d", use_adaln_lora=True, adaln_lora_dim=16,
        rope_enable_fps_modulation=False, use_llm_adapter=False,
    )

    class _BlockPipeline(base_model.CommonPipeline):  # type: ignore[misc]
        adapter_target_modules = ["Block"]

        def __init__(self) -> None:
            pass

    _BlockPipeline().configure_adapter(
        dit_ref,
        {"type": "lora", "rank": 4, "alpha": 4, "dropout": 0.0, "dtype": torch.float32},
    )
    with torch.no_grad():
        for name, param in dit_ref.named_parameters():
            if "lora_B" in name:
                param.normal_(0.0, 0.05)
    fused_lora_util.fuse_cosmos_blocks(dit_ref, fp8_matmul=False)

    x = torch.randn(2, 16, 1, 8, 8)
    t = torch.tensor([0.3, 0.7])
    ctx = torch.randn(2, 16, 64)
    pad_mask = torch.zeros(2, 1, 8, 8)
    x_emb, rope_raw, _ = dit_ref.prepare_embedded_sequence(x, fps=None, padding_mask=pad_mask)
    assert rope_raw is not None
    rope_5d = cosmos_modeling.precompute_rope_cos_sin(rope_raw, x_emb.dtype)
    t_emb, adaln_lora = dit_ref.t_embedder(t.unsqueeze(1))
    t_emb = dit_ref.t_embedding_norm(t_emb)

    noop_offloader = SimpleNamespace(wait_for_block=lambda _i: None, submit_move_blocks_forward=lambda _i: None)
    ref_layer = cosmos_model.TransformerLayer(dit_ref.blocks[0], 0, noop_offloader)
    final_layer = cosmos_model.FinalLayer(dit_ref)
    dit_ref.zero_grad(set_to_none=True)
    ref_out = final_layer(ref_layer((x_emb.detach().requires_grad_(True), t_emb, ctx, rope_5d, adaln_lora, t.unsqueeze(1))))
    ref_out.square().mean().backward()
    ref_grads = {name: param.grad.detach().clone() for name, param in dit_ref.named_parameters()
                 if param.requires_grad and param.grad is not None}

    sac_layer = cosmos_model.TransformerLayer(dit_ref.blocks[0], 0, noop_offloader)
    sac_util.wrap_layers_with_checkpointing(
        [sac_layer], ["TransformerLayer"], sac_util.make_selective_checkpoint(level=4, min_dim=32), interval=1
    )
    dit_ref.zero_grad(set_to_none=True)
    sac_out = final_layer(sac_layer((x_emb.detach().requires_grad_(True), t_emb, ctx, rope_5d, adaln_lora, t.unsqueeze(1))))
    sac_out.square().mean().backward()
    assert torch.allclose(ref_out, sac_out, atol=1e-5, rtol=1e-5)
    for name, ref_grad in ref_grads.items():
        actual_grad = dict(dit_ref.named_parameters())[name].grad
        assert actual_grad is not None and torch.allclose(ref_grad, actual_grad, atol=1e-5, rtol=1e-5), name

    # Regression: default production context_fn must compile with zero graph breaks under dynamic=True
    compiled_layer = cosmos_model.TransformerLayer(dit_ref.blocks[0], 0, noop_offloader)
    sac_util.wrap_layers_with_checkpointing(
        [compiled_layer], ["TransformerLayer"], sac_util.make_selective_checkpoint(level=4), interval=1
    )
    compiled_sac = torch.compile(compiled_layer, backend="aot_eager", fullgraph=True, dynamic=True)
    dit_ref.zero_grad(set_to_none=True)
    compiled_out = final_layer(compiled_sac((x_emb.detach().requires_grad_(True), t_emb, ctx, rope_5d, adaln_lora, t.unsqueeze(1))))
    compiled_out.square().mean().backward()
    assert torch.allclose(ref_out, compiled_out, atol=1e-5, rtol=1e-5)
