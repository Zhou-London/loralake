from pathlib import Path
from typing import Protocol

from rich.text import Text

from ..core.buckets import BucketPlan
from ..core.console import console
from ..core.errors import ExitCode
from ..visual.charts import MetricOverSteps, write_charts
from ..visual.settings import VisualSettings
from ..visual.stats import StepStats
from . import diffpipe, guard
from .layout import RunLayout
from .logparse import LogEvent
from .metrics import StepMetricsFromLog
from .preview import Previewer
from .progress import TrainingProgress
from .settings import TrainSettings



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


def _print_skipped_updates(layout: RunLayout, known_before_training: set[Path]) -> None:
    if skipped := len(diffpipe.nan_event_files(layout) - known_before_training):
        console.print(f"[yellow]有 {skipped:,} 步出现 NaN/inf 梯度，这些步没有更新权重。记录在 {layout.nan_events}")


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


def _write_stats(layout: RunLayout, stats: StepStats, visual: VisualSettings) -> None:
    if not len(stats):
        return
    try:
        stats.write(layout.step_stats)
        write_charts(map(MetricOverSteps, visual.charts), stats, visual.averaged_steps(len(stats)), layout.root)
    except OSError as e:
        console.print(f"[yellow]保存训练统计和曲线失败：{e}")


def _run_once(layout: RunLayout, settings: TrainSettings, visual: VisualSettings, buckets: BucketPlan,
              resume_from: diffpipe.TrainingState | None, keep_existing_log: bool,
              on_saved: diffpipe.SavedCallback) -> int:
    # 续训从保存的那一步接着跑，那一步之后记下的会重新练一遍，所以不要
    stats = StepStats.read(layout.step_stats, up_to_step=resume_from.step) if resume_from else StepStats()
    metrics = StepMetricsFromLog(stats)
    display = TrainingProgress(console, buckets, settings.max_steps, stats, visual,
                               resume_from.step if resume_from else 0, settings.repeats.captions_of_each_image)

    def on_saved_with_stats(label: str) -> None:
        _write_stats(layout, stats, visual)
        on_saved(label)

    watcher = diffpipe.SaveWatcher(layout, on_saved_with_stats)

    def on_event(event: LogEvent | None) -> None:
        # 保存完成是从下一步的输出里看出来的，所以先交给 watcher，这时记下的统计正好到保存的那一步为止
        watcher.handle(event)
        metrics.handle(event)
        display.handle(event)

    with display:
        try:
            exit_code = diffpipe.run_training(layout, resume_from, keep_existing_log, on_event)
        finally:
            _write_stats(layout, stats, visual)
        display.finish(exit_code == ExitCode.OK)
    return exit_code


def _train(layout: RunLayout, settings: TrainSettings, visual: VisualSettings, buckets: BucketPlan,
           resume_from: diffpipe.TrainingState | None, on_saved: diffpipe.SavedCallback) -> int:
    known_before_training = diffpipe.nan_event_files(layout)
    try:
        exit_code = _run_once(layout, settings, visual, buckets, resume_from,
                              keep_existing_log=resume_from is not None, on_saved=on_saved)
    except KeyboardInterrupt:
        diffpipe.collect_adapters(layout, settings.max_steps)
        console.print(f"\n[yellow]训练已中断，已保存的 LoRA 在 {layout.root}")
        print_loras(layout)
        _print_resume_hint(layout, settings)
        return ExitCode.INTERRUPTED
    _print_skipped_updates(layout, known_before_training)
    if exit_code == guard.NAN_EXIT_CODE:
        diffpipe.collect_adapters(layout, settings.max_steps)
        console.print(f"[red]连续 {guard.MAX_UPDATES_SKIPPED_IN_A_ROW} 步都出现 NaN/inf 梯度，已停止训练（权重没有被破坏）")
        print_loras(layout)
        _print_resume_hint(layout, settings)
        return ExitCode.FAILED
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


def run_session(layout: RunLayout, settings: TrainSettings, visual: VisualSettings, buckets: BucketPlan,
                resume_from: diffpipe.TrainingState | None, uploader: RunUploader | None,
                previewer: Previewer | None) -> int:
    upload = uploader.request if uploader else None
    if previewer is not None:
        previewer.start()
    try:
        exit_code = _train(layout, settings, visual, buckets, resume_from,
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
