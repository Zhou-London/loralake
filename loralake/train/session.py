from pathlib import Path
from typing import Protocol

from rich.text import Text

from ..core.buckets import BucketPlan
from ..core.console import console, hint, info, ok, print_usage_error, status, warn
from ..core.errors import ExitCode
from ..visual.charts import write_charts
from ..visual.settings import VisualSettings
from ..visual.stats import StepStats
from . import diffpipe, guard
from .layout import RunLayout
from .logparse import LogEvent
from .metrics import StepMetricsFromLog, chart_of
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
        info(f"no saved training state yet (saves every {settings.save_every_n_steps:,} steps)")
    else:
        hint(f"saved state at step {state.step:,}; resume with: llk --resume {layout.name}")


def _print_skipped_updates(layout: RunLayout, known_before_training: set[Path]) -> None:
    if skipped := len(diffpipe.nan_event_files(layout) - known_before_training):
        warn(f"skipped {skipped:,} step(s) due to non-finite gradients (details: {layout.nan_events})")


def _should_preview_adapter(adapter: diffpipe.CollectedAdapter, settings: TrainSettings) -> bool:
    return settings.renders_previews if adapter.step is None else settings.renders_previews_at(adapter.step)


def _after_each_save(layout: RunLayout, settings: TrainSettings, upload: diffpipe.SavedCallback | None,
                     previewer: Previewer | None) -> diffpipe.SavedCallback:
    def on_saved(label: str) -> None:
        adapters: list[diffpipe.CollectedAdapter] = []
        try:
            adapters = diffpipe.collect_adapters(layout, settings.max_steps)
        except OSError as e:
            warn(f"failed to collect LoRA for {label}: {e}")
        if upload is not None:
            upload(label)
        if previewer is not None:
            for adapter in adapters:
                if _should_preview_adapter(adapter, settings):
                    previewer.request(adapter.path, label)
            previewer.release_training_after_queued_previews()
    return on_saved


def _write_stats(layout: RunLayout, stats: StepStats, visual: VisualSettings) -> None:
    if not len(stats):
        return
    try:
        stats.write(layout.step_stats)
        write_charts(map(chart_of, visual.charts), stats, visual.averaged_steps(len(stats)), layout.root)
    except OSError as e:
        warn(f"failed to write training stats/charts: {e}")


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
        console.print()
        warn(f"training interrupted; saved LoRAs in {layout.root}")
        print_loras(layout)
        _print_resume_hint(layout, settings)
        return ExitCode.INTERRUPTED
    _print_skipped_updates(layout, known_before_training)
    if exit_code == guard.NAN_EXIT_CODE:
        diffpipe.collect_adapters(layout, settings.max_steps)
        print_usage_error(
            f"stopped after {guard.MAX_UPDATES_SKIPPED_IN_A_ROW} consecutive non-finite gradient steps (weights preserved)"
        )
        print_loras(layout)
        _print_resume_hint(layout, settings)
        return ExitCode.FAILED
    if exit_code != ExitCode.OK:
        diffpipe.collect_adapters(layout, settings.max_steps)
        print_usage_error(f"training failed (exit {exit_code}); log: {layout.log}")
        console.print(Text(diffpipe.log_tail(layout.log), style="dim"))
        _print_resume_hint(layout, settings)
        return exit_code

    if not diffpipe.collect_adapters(layout, settings.max_steps):
        print_usage_error(f"no trained LoRA found in {layout.checkpoints}")
        return ExitCode.FAILED
    diffpipe.remove_training_states(layout)
    ok(f"training complete -> {layout.root}")
    print_loras(layout)
    return ExitCode.OK


def _render_baseline_previews(previewer: Previewer) -> None:
    previewer.request(None, "baseline")
    with status("rendering baseline previews ..."):
        previewer.wait_for_queued_previews()


def _render_final_previews(previewer: Previewer, layout: RunLayout) -> None:
    try:
        previewer.request(layout.final_lora, "final")
        with status("rendering final previews ..."):
            previewer.wait_for_queued_previews()
    except KeyboardInterrupt:
        console.print()
        warn("skipped remaining previews")


def run_session(layout: RunLayout, settings: TrainSettings, visual: VisualSettings, buckets: BucketPlan,
                resume_from: diffpipe.TrainingState | None, uploader: RunUploader | None,
                previewer: Previewer | None) -> int:
    upload = uploader.request if uploader else None
    if previewer is not None:
        previewer.start()
    try:
        if previewer is not None and resume_from is None and settings.renders_baseline_previews:
            _render_baseline_previews(previewer)
        exit_code = _train(layout, settings, visual, buckets, resume_from,
                           _after_each_save(layout, settings, upload, previewer))
        if previewer is not None:
            previewer.stop_notifying()
            if exit_code == ExitCode.OK and settings.renders_previews_at(settings.max_steps):
                _render_final_previews(previewer, layout)
    finally:
        if previewer is not None:
            previewer.stop()
    if uploader is None:
        return exit_code
    if exit_code == ExitCode.INTERRUPTED:
        hint(f"auto-upload skipped on interrupt; upload manually: llk --upload {layout.name}")
        return exit_code
    try:
        uploader.finish("final" if exit_code == ExitCode.OK else "partial")
    except KeyboardInterrupt:
        console.print()
        warn(f"upload interrupted; retry with: llk --upload {layout.name}")
        return ExitCode.INTERRUPTED
    return exit_code
