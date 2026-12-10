"""由 DeepSpeed 代替 diffusion-pipe 的 train.py 启动：选定注意力后端并挂上训练监控后运行 train.py。

这个文件在 diffusion-pipe 目录下运行，只能依赖标准库和训练环境里的包，不能 import loralake。
"""

from __future__ import annotations

import json
import os
import random
import re
import runpy
import sys
import time
import tomllib
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Final, Protocol, TypedDict, cast

if TYPE_CHECKING:
    import torch
    from deepspeed.runtime.engine import DeepSpeedEngine
    from torch import nn
    from utils.dataset import PipelineDataLoader
    from utils.pipeline import ManualPipelineModule
    from utils.saver import Saver

    type Tensors = tuple[torch.Tensor, ...]
    type FeaturesAndLabel = tuple[Tensors, Tensors]
    type NamedParameters = list[tuple[str, nn.Parameter]]


class PrepareInputs(Protocol):
    def __call__(self, batch: Batch, *args: object, **kwargs: object) -> FeaturesAndLabel: ...


class DiffusionPipeModel(Protocol):
    prepare_inputs: PrepareInputs


LOG_PREFIX = "[loralake]"
NAN_EXIT_CODE = 86
# 偶尔一步的梯度不是有限值，跳过这一步就行；连着这么多步都是，说明权重或设置出了问题，接着跑只是空转
MAX_UPDATES_SKIPPED_IN_A_ROW = 10
EVENTS_DIR = "nan_events"
HOLD_FILE = "preview_hold"
SEED_FILE = ".seed"
SEED_ENV = "LORALAKE_SEED"
CONFIG_TABLE: Final = "loralake"
CHECKPOINT_EVERY_N_STEPS: Final = "checkpoint_every_n_steps"
PAUSE_AFTER_SAVE_SECONDS: Final = "pause_after_save_seconds"
SAMPLE_START_STEP: Final = "sample_start_step"
ATTENTION_BACKEND: Final = "attention_backend"
# attention_backend 的取值。flash 是 PyTorch 内置的 FlashAttention-2；fa4 是 flash-attn-4 包里的 FlashAttention-4，
# 由 PyTorch 换到 flash 后端的位置上
FLASH_ATTENTION: Final = "flash"
CUDNN_ATTENTION: Final = "cudnn"
FLASH_ATTENTION_4: Final = "fa4"
ATTENTION_BACKENDS: Final = (FLASH_ATTENTION, CUDNN_ATTENTION, FLASH_ATTENTION_4)
FLASH_ATTENTION_4_IMPLEMENTATION = "FA4"
ATTENTION_BACKEND_EXIT_CODE = 87
# 试跑用的形状：Anima 的 DiT 是 16 个头、每个头 128 维
PROBE_HEADS = 16
PROBE_HEAD_DIM = 128
PROBE_TOKENS = 256
ALREADY_RECORDING_INPUTS_MARK = "_loralake_guarded"
PRECOMPUTED_GRAD_NORM_ATTR = "_loralake_total_grad_norm"
HOLD_POLL_SECONDS = 0.2
MAX_LISTED = 20
MAX_REMEMBERED_BATCHES = 8
UNKNOWN_IMAGE_CAPTION_EXCERPT = 30
TAG_SEPARATOR = ","
# 日志里一步一行，t 和 images 两栏都是一个样本一项，用它隔开
SAMPLE_SEPARATOR = ","
# 这个样本的 caption 被换成了空的（uncond_fraction），diffusion-pipe 把它是哪张图也一并抹掉了
NO_CAPTION_IMAGE = "uncond"
# 没有时间步可写时也占住这一栏，后面的 images 才不会错位
NO_TIMESTEPS = "nan"
LAYER_INDEX = re.compile(r"^(\d+)\.")
MAIN_PROCESS_RANK = "0"
MAX_SEED = 2**31


class GuardOptions(TypedDict, total=False):
    checkpoint_every_n_steps: int
    pause_after_save_seconds: float
    sample_start_step: int
    attention_backend: str


class TrainToml(TypedDict, total=False):
    output_dir: str
    dataset: str
    max_steps: int
    loralake: GuardOptions


class DirectoryToml(TypedDict):
    path: str


class DatasetToml(TypedDict, total=False):
    directory: list[DirectoryToml]


class Batch(TypedDict, total=False):
    caption: list[str]
    # 每个样本是（tar 文件, 图片路径）；caption 被换成空的那些样本两项都是 None
    image_spec: list[tuple[str | None, str | None]]


class BatchInfo(TypedDict, total=False):
    captions: list[str]
    image_files: list[str | None]
    t: list[float]
    shape: list[int]


class NanReport(TypedDict, total=False):
    step: int
    epoch: int | None
    seed: int
    loss: float
    t: list[float]
    latent_shape: list[int] | None
    images: list[str]
    nonfinite_grad_params: int
    trainable_params: int
    nonfinite_grad_layers: list[int]
    nonfinite_grad_examples: list[str]
    gpu: str | None
    torch: str


def _argument(flag: str) -> str:
    args = sys.argv[1:]
    for i, arg in enumerate(args):
        if arg == flag and i + 1 < len(args):
            return args[i + 1]
        if arg.startswith(f"{flag}="):
            return arg.split("=", 1)[1]
    raise SystemExit(f"{LOG_PREFIX} missing required argument: {flag}")


def _tags(caption: str) -> frozenset[str]:
    # 打乱过标签顺序的 caption 按标签集合认，不按原文
    return frozenset(tag.strip() for tag in caption.split(TAG_SEPARATOR))


def _image_files(batch: Batch) -> list[str | None]:
    try:
        return [image_file for _, image_file in batch.get("image_spec") or []]
    except (TypeError, ValueError):  # 认不出图片不能连时间步也一起丢掉
        return []


def _image_names_by_tags(config: TrainToml) -> dict[frozenset[str], str]:
    names: dict[frozenset[str], str] = {}
    try:
        dataset = cast(DatasetToml, tomllib.loads(Path(config["dataset"]).read_text(encoding="utf-8")))
        for directory in dataset.get("directory", []):
            for caption_file in Path(directory["path"]).glob("*.txt"):
                names.setdefault(_tags(caption_file.read_text(encoding="utf-8")), caption_file.stem)
    except (OSError, KeyError, tomllib.TOMLDecodeError):
        pass
    return names


def _choose_seed(output_dir: Path) -> int:
    if given := os.environ.get(SEED_ENV):
        return int(given)
    seed_file = output_dir / SEED_FILE
    try:
        return int(seed_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        seed = random.SystemRandom().randrange(MAX_SEED)
        try:
            output_dir.mkdir(parents=True, exist_ok=True)
            seed_file.write_text(f"{seed}\n", encoding="utf-8")
        except OSError:
            pass
        return seed


def _is_main_process() -> bool:
    return os.environ.get("RANK", MAIN_PROCESS_RANK) == MAIN_PROCESS_RANK


def _say(message: str) -> None:
    if _is_main_process():
        print(f"{LOG_PREFIX} {message}", flush=True)


def _write_json(path: Path, data: NanReport) -> None:
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")


def _storage_pointer(tensor: torch.Tensor) -> int:
    # 梯度累积时 split_batch 把完整 batch 切成多个共享底层存储的切片（第二个起 data_ptr 带偏移），
    # 用底层存储地址才能让每个微批都对应回这一个优化步的完整 batch 信息
    return int(tensor.untyped_storage().data_ptr()) or int(tensor.data_ptr())


class BatchRecorder:
    def __init__(self, image_names_by_tags: dict[frozenset[str], str]) -> None:
        self.image_names_by_tags = image_names_by_tags
        self.info_by_latents_pointer: dict[int, BatchInfo] = {}
        self.current: FeaturesAndLabel | None = None
        self.current_epoch: int | None = None

    def remember(self, features: Tensors, batch: Batch) -> None:
        import torch
        try:
            t = features[1]
            info: BatchInfo = {
                "captions": list(batch.get("caption") or []),
                "image_files": _image_files(batch),
                "t": t.detach().float().flatten().tolist() if torch.is_tensor(t) else [],
                "shape": list(features[0].shape),
            }
            pointer = _storage_pointer(features[0])
            self.info_by_latents_pointer.pop(pointer, None)
            self.info_by_latents_pointer[pointer] = info
            while len(self.info_by_latents_pointer) > MAX_REMEMBERED_BATCHES:
                self.info_by_latents_pointer.pop(next(iter(self.info_by_latents_pointer)))
        except (IndexError, TypeError, AttributeError):
            pass

    def current_info(self) -> BatchInfo:
        try:
            if self.current is None:
                return {}
            return self.info_by_latents_pointer.get(_storage_pointer(self.current[0][0]), {})
        except (IndexError, TypeError, AttributeError):
            return {}

    def image_names(self, info: BatchInfo) -> list[str]:
        captions = info.get("captions", [])
        image_files = info.get("image_files", [])
        if len(image_files) != len(captions):
            image_files = [None] * len(captions)
        return [self._image_name(caption, image_file) for caption, image_file in zip(captions, image_files)]

    def _image_name(self, caption: str, image_file: str | None) -> str:
        # diffusion-pipe 把每个样本是哪张图带在 batch 里；没带的时候，按 caption 的标签找 caption 文件
        if image_file:
            return Path(image_file).stem
        if not caption.strip():
            return NO_CAPTION_IMAGE
        return self.image_names_by_tags.get(_tags(caption), caption[:UNKNOWN_IMAGE_CAPTION_EXCERPT])


class PreviewPause:
    def __init__(self, hold_file: Path, timeout_seconds: float, sample_start_step: int = 0) -> None:
        self.hold_file = hold_file
        self.timeout_seconds = timeout_seconds
        self.sample_start_step = sample_start_step

    def should_pause(self, step: int, max_steps: int) -> bool:
        return self.sample_start_step <= step < max_steps

    def hold_until_released(self, step: int) -> None:
        import gc

        import torch
        gc.collect()
        torch.cuda.empty_cache()  # 缓存着没在用的显存还给显卡，让给出图；模型权重和优化器状态不动
        self.hold_file.touch()
        _say(f"paused step {step}")
        deadline = time.monotonic() + self.timeout_seconds
        while self.hold_file.exists():
            if time.monotonic() > deadline:
                _say(f"preview wait timed out after {self.timeout_seconds:g}s; resuming training")
                self.hold_file.unlink(missing_ok=True)
                break
            time.sleep(HOLD_POLL_SECONDS)
        _say(f"resumed step {step}")


class NanGuard:
    def __init__(self, seed: int, events_dir: Path, recorder: BatchRecorder) -> None:
        self.seed = seed
        self.events_dir = events_dir
        self.recorder = recorder
        self.loss: torch.Tensor | None = None
        self.trainable: NamedParameters | None = None
        self.updates_skipped_in_a_row = 0

    def has_finite_gradients(self, engine: DeepSpeedEngine) -> bool:
        import torch
        if self.trainable is None:
            self.trainable = [(name, p) for name, p in engine.module.named_parameters() if p.requires_grad]
        with_grad = [(name, p, grad) for name, p in self.trainable if (grad := p.grad) is not None]
        if not with_grad:
            setattr(engine, PRECOMPUTED_GRAD_NORM_ATTR, None)
            return True
        grad_norms = torch.stack(torch._foreach_norm([grad for _, _, grad in with_grad])).float()
        total_grad_norm = grad_norms.square().sum().sqrt()
        setattr(engine, PRECOMPUTED_GRAD_NORM_ATTR, total_grad_norm.detach())
        weight_max = torch.stack(
            torch._foreach_norm([p.detach() for _, p, _ in with_grad], ord=float("inf"))).float().max()
        finite = torch.isfinite(grad_norms)
        loss = self.loss.float() if self.loss is not None else torch.tensor(float("nan"))
        loss_value, grad_norm, weight_max_value, all_finite = torch.stack(
            [loss.to(grad_norms.device), total_grad_norm, weight_max, finite.all().float()]).tolist()

        step = engine.global_steps + 1
        info = self.recorder.current_info()
        timesteps = SAMPLE_SEPARATOR.join(f"{t:.3f}" for t in info.get("t", [])) or NO_TIMESTEPS
        epoch = self.recorder.current_epoch
        epoch_text = f"epoch {epoch} " if epoch is not None else ""
        step_size_estimate = _step_size_estimate(engine)
        step_size_text = f"d {step_size_estimate:.4g} " if step_size_estimate is not None else ""
        _say(f"step {step} {epoch_text}loss {loss_value:.4g} grad_norm {grad_norm:.4g} "
             f"lora_max {weight_max_value:.4g} {step_size_text}t {timesteps} "
             f"images {SAMPLE_SEPARATOR.join(self.recorder.image_names(info))}")
        if all_finite:
            self.updates_skipped_in_a_row = 0
            return True
        nonfinite = [with_grad[i][0] for i in torch.nonzero(~finite).flatten().tolist()]
        self._record_skipped_update(step, loss_value, nonfinite, len(with_grad), info)
        return False

    def _record_skipped_update(self, step: int, loss: float, nonfinite: list[str], trainable_count: int,
                               info: BatchInfo) -> None:
        import torch
        self.updates_skipped_in_a_row += 1
        _say(f"skipped step {step} ({len(nonfinite)}/{trainable_count} LoRA params had non-finite gradients)")
        report: NanReport = {
            "step": step,
            "epoch": self.recorder.current_epoch,
            "seed": self.seed,
            "loss": loss,
            "t": info.get("t", []),
            "latent_shape": info.get("shape"),
            "images": self.recorder.image_names(info),
            "nonfinite_grad_params": len(nonfinite),
            "trainable_params": trainable_count,
            "nonfinite_grad_layers": sorted({int(m[1]) for name in nonfinite if (m := LAYER_INDEX.match(name))}),
            "nonfinite_grad_examples": nonfinite[:MAX_LISTED],
            "gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None,
            "torch": torch.__version__,
        }
        try:
            self.events_dir.mkdir(parents=True, exist_ok=True)
            _write_json(self.events_dir / f"step{step:06d}-{int(time.time())}.json", report)
        except OSError as e:
            _say(f"failed to write nan event for step {step}: {e!r}")
        if self.updates_skipped_in_a_row >= MAX_UPDATES_SKIPPED_IN_A_ROW:
            _say(f"stopping after {MAX_UPDATES_SKIPPED_IN_A_ROW} consecutive non-finite steps")
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(NAN_EXIT_CODE)


def _step_size_estimate(engine: DeepSpeedEngine) -> float | None:
    # Prodigy 这类自己估计步长的优化器把估计值 d 放在参数组里，diffusion-pipe 往 TensorBoard 写的也是它。
    # 在更新之前读到的，正是这一步要用的那个
    try:
        return float(engine.optimizer.param_groups[0]["d"])
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        return None


def _no_update(*args: object, **kwargs: object) -> None:
    return None


@contextmanager
def without_optimizer_update(optimizer: torch.optim.Optimizer) -> Iterator[None]:
    # DeepSpeed 的 _take_model_step 除了更新权重，还清梯度、推进学习率和步数。只把更新权重换成什么都不做，
    # 其余照常：优化器的动量和权重衰减都不动，同时标上 _step_skipped 让 EMA 跳过这一步
    step_of_instance = vars(optimizer).get("step")  # 学习率调度器会把包装过的 step 放在实例上
    setattr(optimizer, "step", _no_update)
    setattr(optimizer, "_step_skipped", True)
    try:
        yield
    finally:
        if step_of_instance is None:
            delattr(optimizer, "step")
        else:
            setattr(optimizer, "step", step_of_instance)


def _prefer_attention_backend(backend: str) -> None:
    import torch
    if backend == CUDNN_ATTENTION:
        from torch.nn.attention import SDPBackend
        # PyTorch 自己只在 compute capability 9.x/10.x 的显卡（H100、H200、B200、B300）上把 cuDNN 排在第一位
        cudnn = SDPBackend.CUDNN_ATTENTION.value
        others = [other for other in torch._C._get_sdp_priority_order() if other != cudnn]
        torch._C._set_sdp_priority_order([cudnn, *others])
        return
    # cuDNN 的反向传播有 bug：某一行 query 对所有 key 的分数都极低时，query 的梯度是 NaN，前向和 loss 都正常
    # （pytorch/pytorch#196678）。实测约每 1200 步碰上一次，都出在底模第 26 个 block 的自注意力。
    torch.backends.cuda.enable_cudnn_sdp(False)
    if backend == FLASH_ATTENTION_4:
        # PyTorch 2.14 才有这个函数。在这里才导入，flash 就不依赖它
        from torch.nn.attention import activate_flash_attention_impl
        # 把 flash 后端的前向和反向换成 flash-attn-4 的实现，scaled_dot_product_attention 的调用方不用改
        activate_flash_attention_impl(FLASH_ATTENTION_4_IMPLEMENTATION)


def _try_attention_backend(backend: str) -> None:
    # 只允许用选中的后端，按 DiT 自注意力的形状（bf16、没有 mask）跑一次前向和反向。
    # 这张显卡或这套版本跑不了的话，在加载模型之前就报错，而不是到训练第一步
    import torch
    from torch.nn.attention import SDPBackend, sdpa_kernel
    only = SDPBackend.CUDNN_ATTENTION if backend == CUDNN_ATTENTION else SDPBackend.FLASH_ATTENTION
    # 用自己的随机数发生器，不动训练用的随机数：同一个种子换后端，噪声和时间步还是一样的
    query = torch.randn(1, PROBE_HEADS, PROBE_TOKENS, PROBE_HEAD_DIM, device="cuda", dtype=torch.bfloat16,
                        generator=torch.Generator("cuda").manual_seed(0), requires_grad=True)
    with sdpa_kernel(only):
        output = torch.nn.functional.scaled_dot_product_attention(query, query, query)
        (gradient,) = torch.autograd.grad(output.float().sum(), query)
    if not torch.isfinite(gradient).all():
        raise ValueError("probe gradient is not finite")


def use_attention_backend(backend: str) -> None:
    if backend not in ATTENTION_BACKENDS:
        _say(f"unknown {ATTENTION_BACKEND} {backend!r} (valid: {', '.join(ATTENTION_BACKENDS)})")
        raise SystemExit(ATTENTION_BACKEND_EXIT_CODE)
    try:
        _prefer_attention_backend(backend)
        if backend != FLASH_ATTENTION:
            _try_attention_backend(backend)
    except Exception as e:
        _say(f"attention backend {backend} unavailable: {e!r}")
        _say(f"set {ATTENTION_BACKEND}: {FLASH_ATTENTION} in preset or pass --attention-backend {FLASH_ATTENTION}")
        sys.stdout.flush()
        raise SystemExit(ATTENTION_BACKEND_EXIT_CODE) from e
    _say(f"attention backend: {backend}")


def install(recorder: BatchRecorder, nan_guard: NanGuard, checkpoint_every_n_steps: int | None,
            pause: PreviewPause | None, max_steps: int, seed: int = 0) -> None:
    import utils.dataset as dataset_util
    import utils.pipeline as pipeline_util
    import utils.saver as saver_util
    from deepspeed.runtime.engine import DeepSpeedEngine

    dataset_util.EPOCH_SHUFFLE_SEED = seed
    loader_init = dataset_util.PipelineDataLoader.__init__
    loader_next = dataset_util.PipelineDataLoader.__next__
    module_init = pipeline_util.ManualPipelineModule.__init__
    take_model_step = DeepSpeedEngine._take_model_step
    process_step = saver_util.Saver.process_step

    def init_recording_inputs(loader: PipelineDataLoader, dataset: object, model_engine: object,
                              gradient_accumulation_steps: object, model: DiffusionPipeModel, *args: object,
                              **kwargs: object) -> None:
        if not getattr(model, ALREADY_RECORDING_INPUTS_MARK, False):
            prepare_inputs = model.prepare_inputs

            def prepare_and_remember(batch: Batch, *a: object, **k: object) -> FeaturesAndLabel:
                features, label = prepare_inputs(batch, *a, **k)
                recorder.remember(features, batch)
                return features, label

            model.prepare_inputs = prepare_and_remember
            setattr(model, ALREADY_RECORDING_INPUTS_MARK, True)
        loader_init(loader, dataset, model_engine, gradient_accumulation_steps, model, *args, **kwargs)

    def next_batch(loader: PipelineDataLoader) -> FeaturesAndLabel:
        epoch = loader.epoch  # 取出一个 epoch 的最后一个 batch 时 diffusion-pipe 就会加一，所以先记下
        item: FeaturesAndLabel = loader_next(loader)
        recorder.current = item
        recorder.current_epoch = epoch
        return item

    def init_recording_loss(module: ManualPipelineModule, *args: object,
                            loss_fn: Callable[[object, object], torch.Tensor] | None = None,
                            **kwargs: object) -> None:
        recording_loss_fn = loss_fn
        if loss_fn is not None:
            def recording_loss_fn(output: object, label: object) -> torch.Tensor:
                loss = loss_fn(output, label)
                nan_guard.loss = loss.detach()
                return loss
        module_init(module, *args, loss_fn=recording_loss_fn, **kwargs)

    def checked_model_step(engine: DeepSpeedEngine, *args: object, **kwargs: object) -> object:
        setattr(engine.optimizer, "_step_skipped", False)
        try:
            if nan_guard.has_finite_gradients(engine):
                return take_model_step(engine, *args, **kwargs)
            with without_optimizer_update(engine.optimizer):
                return take_model_step(engine, *args, **kwargs)
        finally:
            setattr(engine, PRECOMPUTED_GRAD_NORM_ATTR, None)

    def process_step_and_checkpoint(saver: Saver, step: int, examples: int) -> tuple[bool, bool]:
        checkpointed, saved = process_step(saver, step, examples)
        if checkpoint_every_n_steps and step % checkpoint_every_n_steps == 0 and not checkpointed:
            saver.save_checkpoint(step, examples)
            checkpointed = True
        # 最后一步不用停：训练进程马上就退出，最终的预览图在那之后出
        if saved and pause is not None and pause.should_pause(step, max_steps):
            pause.hold_until_released(step)
        return checkpointed, saved

    dataset_util.PipelineDataLoader.__init__ = init_recording_inputs
    dataset_util.PipelineDataLoader.__next__ = next_batch
    pipeline_util.ManualPipelineModule.__init__ = init_recording_loss
    DeepSpeedEngine._take_model_step = checked_model_step
    saver_util.Saver.process_step = process_step_and_checkpoint


def main() -> None:
    pipe_dir = Path.cwd()
    # 脚本所在目录（loralake/train）里有 models.py、settings.py，会挡住 diffusion-pipe 的同名包
    sys.path[0] = str(pipe_dir)
    config = cast(TrainToml, tomllib.loads(Path(_argument("--config")).read_text(encoding="utf-8")))
    output_dir = Path(config["output_dir"])
    seed = _choose_seed(output_dir)

    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    _say(f"seed {seed} (set {SEED_ENV}={seed} to reproduce)")

    options = config.get(CONFIG_TABLE, {})
    use_attention_backend(options.get(ATTENTION_BACKEND, FLASH_ATTENTION))
    recorder = BatchRecorder(_image_names_by_tags(config))
    pause_seconds = float(options.get(PAUSE_AFTER_SAVE_SECONDS, 0))
    sample_start_step = int(options.get(SAMPLE_START_STEP, 0))
    install(recorder, NanGuard(seed, output_dir / EVENTS_DIR, recorder),
            checkpoint_every_n_steps=int(options.get(CHECKPOINT_EVERY_N_STEPS, 0)) or None,
            pause=PreviewPause(output_dir / HOLD_FILE, pause_seconds, sample_start_step) if pause_seconds else None,
            max_steps=int(config.get("max_steps", 0)),
            seed=seed)
    train_script = pipe_dir / "train.py"
    sys.argv[0] = str(train_script)
    runpy.run_path(str(train_script), run_name="__main__")


if __name__ == "__main__":
    main()
