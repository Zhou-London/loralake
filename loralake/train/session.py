from typing import Protocol

from rich.text import Text

from ..core.console import console
from ..core.errors import ExitCode
from . import diffpipe
from .buckets import BucketPlan
from .layout import RunLayout
from .logparse import LogEvent
from .preview import Previewer
from .progress import TrainingProgress
from .settings import TrainSettings

MAX_NAN_RETRIES = 3
BACKWARD_MODULES_SHOWN = 3


class RunUploader(Protocol):
    def request(self, label: str) -> None: ...

    def finish(self, label: str) -> bool: ...


def print_loras(layout: RunLayout) -> None:
    for lora in layout.loras():
        console.print(f"  {lora.name}")


def _print_resume_hint(layout: RunLayout, settings: TrainSettings) -> None:
    state = diffpipe.latest_training_state(layout)
    if state is None:
        console.print(f"[dim]还没有保存训练状态（每 {settings.save_every_n_steps:,} 步保存一次），无法续训")
    else:
        console.print(f"已保存第 {state.step:,} 步的训练状态，继续训练: [bold]llk --resume {layout.name}")


def _print_nan_event(event: diffpipe.NanEvent) -> None:
    report = event.report
    console.print(f"[yellow]第 {report.get('step', '?')} 步出现 NaN/inf 梯度，已在更新权重之前停下（权重没有被破坏）")
    if t := report.get("t"):
        console.print(f"  时间步 t: {min(t):.3f}～{max(t):.3f}，loss {report.get('loss')}")
    if images := report.get("images"):
        console.print(Text(f"  图片: {', '.join(images)}"))
    if "nonfinite_grad_params" in report:
        layers = report.get("nonfinite_grad_layers") or []
        where = f"，流水线第 {layers[0]}～{layers[-1]} 层" if layers else ""
        console.print(f"  非有限梯度: {report['nonfinite_grad_params']}/{report.get('trainable_params', '?')} "
                      f"个 LoRA 参数{where}")
    replay = report.get("replay") or {}
    if "error" in replay:
        console.print(f"  [dim]重放失败: {replay['error']}")
    elif replay:
        verdict = "复现了" if replay.get("reproduced") else "没有复现（可能是不确定的计算）"
        console.print(f"  用同一 batch 重放: {verdict}；最先出现非有限值的前向输出: "
                      f"{replay.get('first_nonfinite_forward') or '无'}")
        if backward := replay.get("nonfinite_backward_order"):
            console.print(Text(f"  反向传播中最先出现非有限梯度的模块: {', '.join(backward[:BACKWARD_MODULES_SHOWN])}"))
    console.print(f"[dim]  详细信息: {event.file}")


def _after_each_save(layout: RunLayout, final_step: int, upload: diffpipe.SavedCallback | None,
                     previewer: Previewer | None) -> diffpipe.SavedCallback:
    def on_saved(label: str) -> None:
        loras = []
        try:
            # 先整理再上传，仓库里的中间版本才是 <名字>-<步数>.safetensors，而不是埋在 checkpoints/ 里
            loras = diffpipe.collect_adapters(layout, final_step)
        except OSError as e:  # 训练还在跑，移不动就留在 checkpoints/ 里，结束时再收集
            console.print(f"[yellow]整理{label}的 LoRA 失败：{e}")
        if upload is not None:
            upload(label)
        if previewer is not None:
            for lora in loras:
                previewer.request(lora, label)
            previewer.release_training_after_queued_previews()
    return on_saved


def _run_once(layout: RunLayout, settings: TrainSettings, buckets: BucketPlan,
              resume_from: diffpipe.TrainingState | None, keep_existing_log: bool,
              on_saved: diffpipe.SavedCallback) -> int:
    display = TrainingProgress(console, buckets, settings.max_steps, resume_from.step if resume_from else 0)
    watcher = diffpipe.SaveWatcher(layout, on_saved)

    def on_event(event: LogEvent | None) -> None:
        display.handle(event)
        watcher.handle(event)

    with display:
        exit_code = diffpipe.run_training(layout, resume_from, keep_existing_log, on_event)
        display.finish(exit_code == ExitCode.OK)
    return exit_code


def _train_retrying_after_nan(layout: RunLayout, settings: TrainSettings, buckets: BucketPlan,
                              resume_from: diffpipe.TrainingState | None, on_saved: diffpipe.SavedCallback) -> int:
    try:
        for attempt in range(MAX_NAN_RETRIES + 1):
            known_events = diffpipe.nan_event_files(layout)
            exit_code = _run_once(layout, settings, buckets, resume_from,
                                  keep_existing_log=resume_from is not None or attempt > 0, on_saved=on_saved)
            if not (events := diffpipe.nan_events_since(layout, known_events)):
                break
            _print_nan_event(events[-1])
            if attempt == MAX_NAN_RETRIES:
                diffpipe.collect_adapters(layout, settings.max_steps)
                console.print(f"[red]重试 {MAX_NAN_RETRIES} 次后仍然出现 NaN，停止训练。诊断信息在 {layout.nan_events}")
                print_loras(layout)
                _print_resume_hint(layout, settings)
                return ExitCode.FAILED
            resume_from = diffpipe.latest_training_state(layout)
            where = f"第 {resume_from.step:,} 步的训练状态" if resume_from else "开头（还没有保存训练状态）"
            console.print(f"[yellow]回退到{where}，换一个随机种子重试（{attempt + 1}/{MAX_NAN_RETRIES}）")
    except KeyboardInterrupt:
        diffpipe.collect_adapters(layout, settings.max_steps)
        console.print(f"\n[yellow]训练已中断，已保存的 LoRA 在 {layout.root}")
        print_loras(layout)
        _print_resume_hint(layout, settings)
        return ExitCode.INTERRUPTED
    if exit_code != ExitCode.OK:
        diffpipe.collect_adapters(layout, settings.max_steps)
        console.print(f"[red]训练失败 (exit {exit_code})，日志: {layout.log}")
        console.print(Text(diffpipe.log_tail(layout.log), style="dim"))
        _print_resume_hint(layout, settings)
        return exit_code

    if not diffpipe.collect_adapters(layout, settings.max_steps):
        console.print(f"[red]在 {layout.checkpoints} 中没有找到训练好的 LoRA")
        return ExitCode.FAILED
    diffpipe.remove_training_states(layout)
    console.print(f"[green]训练完成，LoRA 已保存到 {layout.root}")
    print_loras(layout)
    return ExitCode.OK


def _render_final_previews(previewer: Previewer, layout: RunLayout) -> None:
    try:
        previewer.request(layout.final_lora, "最终结果")
        with console.status("正在出预览图 ..."):
            previewer.wait_for_queued_previews()
    except KeyboardInterrupt:
        console.print("\n[yellow]已跳过剩下的预览图")


def run_session(layout: RunLayout, settings: TrainSettings, buckets: BucketPlan,
                resume_from: diffpipe.TrainingState | None, uploader: RunUploader | None,
                previewer: Previewer | None) -> int:
    upload = uploader.request if uploader else None
    if previewer is not None:
        previewer.start()
    try:
        exit_code = _train_retrying_after_nan(layout, settings, buckets, resume_from,
                                              _after_each_save(layout, settings.max_steps, upload, previewer))
        if previewer is not None:
            previewer.stop_notifying()  # 之后统一上传最终结果
            if exit_code == ExitCode.OK:
                _render_final_previews(previewer, layout)
    finally:
        if previewer is not None:
            previewer.stop()
    if uploader is None:
        return exit_code
    if exit_code == ExitCode.INTERRUPTED:
        console.print(f"[dim]中断时没有自动上传，需要的话运行 llk --upload {layout.name}")
        return exit_code
    try:
        uploader.finish("最终结果" if exit_code == ExitCode.OK else "中断前的结果")
    except KeyboardInterrupt:
        console.print(f"\n[yellow]上传已中断，重新上传: llk --upload {layout.name}")
        return ExitCode.INTERRUPTED
    return exit_code
