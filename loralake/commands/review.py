import asyncio
from dataclasses import replace
from pathlib import Path

from rich.progress import Progress, TaskID

from ..core.config import Config
from ..core.console import byte_progress, console, count_progress, hint, kv_table, ok, status, warn
from ..core.dataset import Record, available_records, require_dataset
from ..core.errors import CommandError, ExitCode
from ..core.net import RemoteFile, download_verified, make_client
from ..download.booru import Danbooru
from ..preprocess.passes.dedup import DedupPass, RelatedPairs, find_related_pairs
from ..preprocess.pipeline import DatasetState, PassRuntime, run_passes
from ..preprocess.review import ReviewSession, bind_to_first_free_port
from ..preprocess.state import REVIEW_FILE, BucketOptions, Curation, SelectOptions
from ..preprocess.strategies.anima import anima_compile_passes, anima_signal_passes
from ..presets import Preset
from .preprocess import what_does_not_fill_a_batch

THUMBNAIL_DIR = ".thumbs"


async def _download(what: str, files: dict[Path, RemoteFile], config: Config) -> None:
    with byte_progress() as progress:
        async with make_client(config) as client:
            for target, remote in files.items():
                download = progress.add_task(f"download {what}", total=None)
                await download_verified(
                    client, remote, target,
                    lambda received, total: progress.update(download, completed=received, total=total or None),
                )


def _ensure_files(what: str, files: dict[Path, RemoteFile], config: Config) -> None:
    asyncio.run(_download(what, files, config))


def _resolve_parent_posts(records: list[Record], config: Config) -> dict[str, int | None]:
    async def fetch() -> dict[str, int | None]:
        async with make_client(config) as client:
            return await Danbooru(client, config).parents_not_yet_recorded(records)

    with status("querying Danbooru parent posts..."):
        return asyncio.run(fetch())


def _resolve_current_tag_names(tags: list[str], config: Config) -> dict[str, str | None]:
    async def fetch() -> dict[str, str | None]:
        async with make_client(config) as client:
            return await Danbooru(client, config).current_tag_names(tags)

    with status("resolving renamed Danbooru tags..."):
        return asyncio.run(fetch())


class _PassProgressTracker:
    def __init__(self) -> None:
        self._progress: Progress | None = None
        self._label: str | None = None
        self._task: TaskID | None = None

    def update(self, label: str, done: int, total: int) -> None:
        if self._progress is None or self._label != label:
            self.close()
            self._progress = count_progress()
            self._progress.start()
            self._label = label
            self._task = self._progress.add_task(label, total=total)
        assert self._task is not None
        self._progress.update(self._task, completed=done, total=total)
        if done >= total:
            self.close()

    def close(self) -> None:
        if self._progress is not None:
            self._progress.stop()
            self._progress = None
            self._label = None
            self._task = None


def _on_or_off(on: bool) -> str:
    return "on" if on else "off"


def _pipeline_summary(options: SelectOptions, include_quality: bool, white_bg_loss_weight: float) -> str:
    return (
        f"{len(options.actions)} preset action(s) · dedup {_on_or_off(options.dedup)} · "
        f"tagger {_on_or_off(options.add_missing_tags)} · aesthetic {_on_or_off(include_quality)} · "
        f"white-bg {white_bg_loss_weight:g}"
    )


def _bucket_summary(session: ReviewSession) -> str:
    buckets = session.buckets
    not_filling = what_does_not_fill_a_batch(buckets)
    dropped = f"[yellow]{not_filling}[/]" if not_filling else "no drops"
    return (
        f"batch {buckets.batch_size} · {buckets.uses_of_each_image_in_an_epoch}x/epoch · "
        f"{len(buckets.aspect_ratios)} ARs · {dropped}"
    )


def _start_session(dataset_dir: Path, preset: Preset, config: Config) -> ReviewSession:
    options, settings = preset.select, preset.train
    records = available_records(dataset_dir)
    curation = Curation.load(dataset_dir)
    tracker = _PassProgressTracker()
    runtime = PassRuntime(
        cache_dir=config.cache_dir,
        compute_missing=True,
        white_bg_loss_weight=settings.dataset.white_bg_loss_weight,
        ensure_files=lambda label, files: _ensure_files(label, files, config),
        on_progress=tracker.update,
        on_warning=warn,
        resolve_parent_posts=lambda recs: _resolve_parent_posts(recs, config),
        resolve_current_tag_names=lambda tags: _resolve_current_tag_names(tags, config),
    )
    related_pairs: RelatedPairs | None = None
    try:
        initial = DatasetState.from_records(dataset_dir, records, curation, options)
        base_state = run_passes(
            initial,
            anima_signal_passes(
                options, preset.caption,
                white_bg_loss_weight=settings.dataset.white_bg_loss_weight,
            ),
            runtime,
        )
        if options.dedup:
            pre_dedup = DedupPass().run(base_state, runtime)
            base_state = replace(base_state, raw_records=pre_dedup.raw_records, records=pre_dedup.records)
            related_pairs = find_related_pairs(dataset_dir, list(base_state.records))
    finally:
        tracker.close()

    default_buckets = BucketOptions(
        max_buckets=settings.dataset.max_buckets,
        min_bucket_size=settings.dataset.min_bucket_size,
        ar_buckets=settings.dataset.ar_buckets,
    )
    session = ReviewSession(
        base_state,
        config.derived_dir / dataset_dir.name / THUMBNAIL_DIR,
        settings.batch_size,
        settings.repeats.uses_of_each_image,
        settings.dataset.resolutions,
        compile_passes=anima_compile_passes(preset.caption),
        related_pairs=related_pairs,
        default_buckets=default_buckets,
        runtime=runtime,
    )
    rows: list[tuple[str, str]] = [
        ("pipeline", _pipeline_summary(options, preset.caption.include_quality, settings.dataset.white_bg_loss_weight)),
        ("dataset", f"{dataset_dir} ({len(session.state.active_records):,} active, "
                    f"{session.kept_count:,} kept, {session.excluded_count:,} excluded)"),
    ]
    if (dedup := session.state.dedup) is not None:
        rows.append(("dedup", f"{len(dedup.auto_dropped):,} auto-dropped · "
                              f"{len(dedup.groups):,} groups ({len(dedup.pending):,} pending)"))
    rows.append(("buckets", _bucket_summary(session)))
    kv_table(rows)
    return session


def review(dataset: str, preset: Preset, port: int, config: Config) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    if not available_records(dataset_dir):
        raise CommandError("no available images")
    session = _start_session(dataset_dir, preset, config)
    try:
        server = bind_to_first_free_port(port, session)
    except OSError as e:
        raise CommandError(f"failed to start review server: {e}") from e

    ok(f"review UI -> [bold]http://localhost:{server.port}/[/]")
    hint(f"changes save live to {dataset_dir / REVIEW_FILE}; press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    edited_count = sum(session.state.is_edited(record.key) for record in session.state.active_records)
    console.print()
    kv_table([
        ("summary", f"{session.kept_count:,} kept · {session.excluded_count:,} excluded · "
                    f"{edited_count:,} edited · {len(session.curation.actions)} actions · "
                    f"{len(session.unsettled_groups):,} pending dedup"),
        ("buckets", _bucket_summary(session)),
    ])
    return ExitCode.OK
