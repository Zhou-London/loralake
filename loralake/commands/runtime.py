import asyncio
from pathlib import Path

from rich.progress import Progress, TaskID

from ..core.config import Config
from ..core.console import byte_progress, count_progress, status, warn
from ..core.dataset import Record
from ..core.net import RemoteFile, download_verified, make_client
from ..download.booru import Danbooru
from ..preprocess.pipeline import PassRuntime


async def _download(what: str, files: dict[Path, RemoteFile], config: Config) -> None:
    with byte_progress() as progress:
        async with make_client(config) as client:
            for target, remote in files.items():
                download = progress.add_task(f"download {what}", total=None)
                await download_verified(
                    client, remote, target,
                    lambda received, total: progress.update(download, completed=received, total=total or None),
                )


def ensure_files(what: str, files: dict[Path, RemoteFile], config: Config) -> None:
    asyncio.run(_download(what, files, config))


def resolve_parent_posts(records: list[Record], config: Config) -> dict[str, int | None]:
    async def fetch() -> dict[str, int | None]:
        async with make_client(config) as client:
            return await Danbooru(client, config).parents_not_yet_recorded(records)

    with status("querying Danbooru parent posts..."):
        return asyncio.run(fetch())


def resolve_current_tag_names(tags: list[str], config: Config) -> dict[str, str | None]:
    async def fetch() -> dict[str, str | None]:
        async with make_client(config) as client:
            return await Danbooru(client, config).current_tag_names(tags)

    with status("resolving renamed Danbooru tags..."):
        return asyncio.run(fetch())


class PassProgressTracker:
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


def build_pass_runtime(
    config: Config,
    white_bg_loss_weight: float,
    *,
    compute_missing: bool,
    tracker: PassProgressTracker | None = None,
) -> PassRuntime:
    if not compute_missing:
        return PassRuntime(cache_dir=config.cache_dir, white_bg_loss_weight=white_bg_loss_weight)
    return PassRuntime(
        cache_dir=config.cache_dir,
        compute_missing=True,
        white_bg_loss_weight=white_bg_loss_weight,
        ensure_files=lambda label, files: ensure_files(label, files, config),
        on_progress=tracker.update if tracker is not None else None,
        on_warning=warn,
        resolve_parent_posts=lambda recs: resolve_parent_posts(recs, config),
        resolve_current_tag_names=lambda tags: resolve_current_tag_names(tags, config),
    )
