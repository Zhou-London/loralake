"""把一次训练跑到结束：启动 diffusion-pipe，出现 NaN 时回退重试，结束、中断或失败后收集 LoRA。

训练输出目录 output/<名字>/ 的布局：

  run.json                 本次用到的全部设置（manifest.py）
  dataset.toml train.toml  生成的 diffusion-pipe 配置
  train.log                diffusion-pipe 的完整输出
  checkpoints/             diffusion-pipe 的 output_dir：训练状态、刚保存的 LoRA（保存完就移走）、
                           TensorBoard 日志、nan_events/
  <名字>.safetensors        练完全部步数的 LoRA；中间版本是 <名字>-<步数>.safetensors，训练中每保存一次就多一个
  samples/                 各次保存的 LoRA 出的预览图（preview.py，预设的 sample_count 大于 0 时才有）
"""

from pathlib import Path
from typing import Any

from rich.text import Text

from ..core.console import console
from ..transfer.auto_upload import AutoUploader
from . import diffpipe, guard
from .buckets import BucketPlan
from .preview import Previewer
from .settings import TrainSettings

LOG_FILE = "train.log"
CHECKPOINT_DIR = diffpipe.CHECKPOINT_DIR
# 出现 NaN 时回退到上一个训练状态重试的次数
MAX_NAN_RETRIES = 3


def print_lora(run_dir: Path) -> None:
    for lora in sorted(run_dir.glob("*.safetensors")):
        console.print(f"  {lora.name}")


def _print_resume_hint(run_dir: Path, settings: TrainSettings) -> None:
    state = diffpipe.latest_training_state(run_dir / CHECKPOINT_DIR)
    if state is None:
        console.print(f"[dim]还没有保存训练状态（每 {settings.save_every_steps:,} 步保存一次），无法续训")
    else:
        console.print(f"已保存第 {state.step:,} 步的训练状态，继续训练: [bold]llk --resume {run_dir.name}")


def _print_nan_event(event: dict[str, Any]) -> None:
    """event 是 guard.py 写下的诊断信息。"""
    step = event.get("step", "?")
    console.print(f"[yellow]第 {step} 步出现 NaN/inf 梯度，已在更新权重之前停下（权重没有被破坏）")
    if t := event.get("t"):
        console.print(f"  时间步 t: {min(t):.3f}～{max(t):.3f}，loss {event.get('loss')}")
    if images := event.get("images"):
        console.print(Text(f"  图片: {', '.join(images)}"))
    if "nonfinite_grad_params" in event:
        layers = event.get("nonfinite_grad_layers") or []
        where = f"，流水线第 {layers[0]}～{layers[-1]} 层" if layers else ""
        console.print(f"  非有限梯度: {event['nonfinite_grad_params']}/{event.get('trainable_params', '?')} 个 LoRA 参数{where}")
    replay = event.get("replay") or {}
    if "error" in replay:
        console.print(f"  [dim]重放失败: {replay['error']}")
    elif replay:
        verdict = "复现了" if replay.get("reproduced") else "没有复现（可能是不确定的计算）"
        console.print(f"  用同一 batch 重放: {verdict}；最先出现非有限值的前向输出: "
                      f"{replay.get('first_nonfinite_forward') or '无'}")
        if backward := replay.get("nonfinite_backward_order"):
            console.print(Text(f"  反向传播中最先出现非有限梯度的模块: {', '.join(backward[:3])}"))
    console.print(f"[dim]  详细信息: {event['_file']}")


def saved_callback(run_dir: Path, final_step: int, upload: diffpipe.SavedCallback | None,
                   previewer: Previewer | None = None) -> diffpipe.SavedCallback:
    """训练中每次保存完成后要做的事：把刚保存的 LoRA 移到训练输出目录（中途就能拿去用），然后才自动上传，
    这样仓库里的中间版本也是 <名字>-<步数>.safetensors，而不是埋在 checkpoints/ 里；最后排队给它出预览图。"""
    def on_saved(label: str) -> None:
        collected: list[Path] = []
        try:
            collected = diffpipe.collect_adapters(run_dir / CHECKPOINT_DIR, run_dir, final_step, required=False)
        except OSError as e:  # 训练还在跑，移不动就留在 checkpoints/ 里，结束时再收集
            console.print(f"[yellow]整理{label}的 LoRA 失败：{e}")
        if upload is not None:
            upload(label)
        if previewer is not None:
            for lora in collected:
                previewer.request(lora, label)
            previewer.resume_training()  # 训练在等预览图的话，这次保存的图出完就让它继续
    return on_saved


def _train(run_dir: Path, train_config_file: Path, settings: TrainSettings, buckets: BucketPlan,
           resume_from: diffpipe.TrainingState | None, on_saved: diffpipe.SavedCallback) -> int:
    checkpoint_dir = run_dir / CHECKPOINT_DIR
    log_file = run_dir / LOG_FILE
    try:
        for attempt in range(MAX_NAN_RETRIES + 1):
            known_events = diffpipe.nan_event_files(checkpoint_dir)
            exit_code = diffpipe.run_training(train_config_file, log_file, buckets, settings.steps, console,
                                              checkpoint_dir, resume_from, append_log=attempt > 0,
                                              on_saved=on_saved)
            if not (events := diffpipe.nan_events(checkpoint_dir, known_events)):
                break
            _print_nan_event(events[-1])
            if attempt == MAX_NAN_RETRIES:
                diffpipe.collect_adapters(checkpoint_dir, run_dir, settings.steps, required=False)
                console.print(f"[red]重试 {MAX_NAN_RETRIES} 次后仍然出现 NaN，停止训练。诊断信息在 "
                              f"{checkpoint_dir / guard.EVENTS_DIR}")
                print_lora(run_dir)
                _print_resume_hint(run_dir, settings)
                return 1
            resume_from = diffpipe.latest_training_state(checkpoint_dir)
            where = f"第 {resume_from.step:,} 步的训练状态" if resume_from else "开头（还没有保存训练状态）"
            console.print(f"[yellow]回退到{where}，换一个随机种子重试（{attempt + 1}/{MAX_NAN_RETRIES}）")
    except KeyboardInterrupt:
        diffpipe.collect_adapters(checkpoint_dir, run_dir, settings.steps, required=False)
        console.print(f"\n[yellow]训练已中断，已保存的 LoRA 在 {run_dir}")
        print_lora(run_dir)
        _print_resume_hint(run_dir, settings)
        return 130
    if exit_code != 0:
        diffpipe.collect_adapters(checkpoint_dir, run_dir, settings.steps, required=False)
        console.print(f"[red]训练失败 (exit {exit_code})，日志: {log_file}")
        console.print(Text(diffpipe.log_tail(log_file), style="dim"))
        _print_resume_hint(run_dir, settings)
        return exit_code

    try:
        diffpipe.collect_adapters(checkpoint_dir, run_dir, settings.steps)
    except diffpipe.DiffusionPipeError as e:
        console.print(f"[red]{e}")
        return 1
    diffpipe.remove_training_state(checkpoint_dir)
    console.print(f"[green]训练完成，LoRA 已保存到 {run_dir}")
    print_lora(run_dir)
    return 0


def _finish_previews(previewer: Previewer, run_dir: Path, exit_code: int) -> None:
    """训练进程退出后：练完了就给最终的 LoRA 也出图，并等排着队的图都出完；没练完就不再出图。"""
    previewer.on_done = None  # 之后由 run_session 统一上传最终结果
    if exit_code != 0:
        return
    try:
        previewer.request(run_dir / f"{run_dir.name}.safetensors", "最终结果")
        with console.status("正在出预览图 ..."):
            previewer.wait()
    except KeyboardInterrupt:
        console.print("\n[yellow]已跳过剩下的预览图")


def run_session(run_dir: Path, train_config_file: Path, settings: TrainSettings, buckets: BucketPlan,
                resume_from: diffpipe.TrainingState | None, uploader: AutoUploader | None,
                previewer: Previewer | None = None) -> int:
    """训练到结束，返回退出码（130 是被 Ctrl+C 中断）。有 uploader 时每次保存后在后台上传，结束后再传一次；
    有 previewer 时每次保存后在后台出预览图，出完也会上传。"""
    upload = uploader.request if uploader else None
    if previewer is not None:
        previewer.on_done = upload
        previewer.start()
    try:
        exit_code = _train(run_dir, train_config_file, settings, buckets, resume_from,
                           saved_callback(run_dir, settings.steps, upload, previewer))
        if previewer is not None:
            _finish_previews(previewer, run_dir, exit_code)
    finally:
        if previewer is not None:
            previewer.stop()  # 不管怎么结束的，都把出图进程关掉
    if uploader is None:
        return exit_code
    if exit_code == 130:
        console.print(f"[dim]中断时没有自动上传，需要的话运行 llk --upload {run_dir.name}")
        return exit_code
    try:
        uploader.finish("最终结果" if exit_code == 0 else "中断前的结果")
    except KeyboardInterrupt:
        console.print(f"\n[yellow]上传已中断，重新上传: llk --upload {run_dir.name}")
        return 130
    return exit_code
