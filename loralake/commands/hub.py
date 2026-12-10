from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError

from ..core.config import Config
from ..core.console import confirm_or_cancel, console, info, kv_table, ok, print_error, print_usage_error, warn
from ..core.dataset import find_dataset
from ..core.errors import Cancelled, CommandError, ExitCode, LoralakeError
from ..core.files import folder_size, human_size
from ..transfer.archive import ARCHIVE_SUFFIX, archive_path
from ..transfer.hub import (
    DATASETS_DIR,
    RUNS_DIR,
    Hub,
    RepoContents,
    archive_path_in_repo,
    describe_error,
    run_path_in_repo,
)
from .archive import pack, unpack

RERUN_HINT = "rerun the same command to retry"


@contextmanager
def _explaining_hub_failures() -> Iterator[None]:
    try:
        yield
    except HfHubHTTPError as e:
        raise CommandError(describe_error(e)) from e
    except OSError as e:
        raise CommandError(describe_error(e), hint=RERUN_HINT) from e


def _interrupted() -> ExitCode:
    console.print()
    warn(f"interrupted; {RERUN_HINT}")
    return ExitCode.INTERRUPTED


def _is_a_single_path_component(name: str) -> bool:
    return name not in ("", ".", "..") and "/" not in name


def _local_runs(config: Config) -> list[Path]:
    if not config.output_dir.is_dir():
        return []
    return sorted(path for path in config.output_dir.iterdir() if path.is_dir() and not path.name.startswith("."))


def _upload_run(hub: Hub, run_dir: Path, assume_yes: bool) -> None:
    confirm_or_cancel(f"Upload run {run_dir} ({human_size(folder_size(run_dir))}) to "
                      f"{hub.repo_id}/{run_path_in_repo(run_dir.name)}/?", assume_yes)
    hub.create_private_repo_if_missing()
    ok(f"uploaded -> {hub.mirror_run(run_dir, run_dir.name)}")


def _upload_dataset(hub: Hub, dataset_dir: Path, assume_yes: bool, config: Config) -> None:
    archive = archive_path(dataset_dir.name, config.dataset_dir)
    confirm_or_cancel(f"Pack and upload dataset {dataset_dir.name} to "
                      f"{hub.repo_id}/{archive_path_in_repo(archive.name)}?", assume_yes)
    pack(str(dataset_dir), assume_yes=True, config=config)
    hub.create_private_repo_if_missing()
    hub.upload_archive(archive)
    ok(f"uploaded -> {hub.url(DATASETS_DIR)}")


def _upload_run_or_dataset(name: str, assume_yes: bool, config: Config) -> None:
    run_dir = config.output_dir / name
    is_run = _is_a_single_path_component(name) and run_dir.is_dir()
    dataset_dir = None if is_run else find_dataset(name, config.dataset_dir)
    if not is_run and dataset_dir is None:
        raise CommandError(f"run {run_dir} or dataset {name} not found")
    with _explaining_hub_failures():
        hub = Hub.connect(config, write=True)
        if dataset_dir is None:
            _upload_run(hub, run_dir, assume_yes)
        else:
            _upload_dataset(hub, dataset_dir, assume_yes, config)


def _upload_each(names: list[str], assume_yes: bool, config: Config) -> ExitCode:
    exit_code = ExitCode.OK
    for name in names:
        try:
            _upload_run_or_dataset(name, assume_yes, config)
        except Cancelled:
            info("cancelled")
            exit_code = ExitCode.FAILED
        except LoralakeError as e:
            print_error(e)
            exit_code = ExitCode.FAILED
    return exit_code


def _upload_all_runs(assume_yes: bool, config: Config) -> ExitCode:
    runs = _local_runs(config)
    if not runs:
        raise CommandError(f"no runs under {config.output_dir}")
    with _explaining_hub_failures():
        hub = Hub.connect(config, write=True)
        sizes = {run: folder_size(run) for run in runs}
        kv_table([(run.name, human_size(sizes[run])) for run in runs])
        confirm_or_cancel(f"Upload {len(runs)} run(s) ({human_size(sum(sizes.values()))}) to "
                          f"{hub.repo_id}/{RUNS_DIR}/?", assume_yes)
        hub.create_private_repo_if_missing()

    failed: list[str] = []
    for number, run in enumerate(runs, 1):
        console.print(f"[bold]({number}/{len(runs)})[/] {run.name}")
        try:
            hub.mirror_run(run, run.name)
        except OSError as e:
            print_usage_error(f"upload failed for {run.name}: {e}")
            failed.append(run.name)
    if failed:
        raise CommandError(f"{len(failed)} upload(s) failed: {', '.join(failed)}", hint=RERUN_HINT)
    ok(f"uploaded -> {hub.url(RUNS_DIR)}")
    return ExitCode.OK


def upload(names: list[str], assume_yes: bool, config: Config) -> ExitCode:
    try:
        return _upload_each(names, assume_yes, config) if names else _upload_all_runs(assume_yes, config)
    except KeyboardInterrupt:
        return _interrupted()


def _fetch_run(hub: Hub, name: str, assume_yes: bool, config: Config) -> ExitCode:
    target = config.output_dir / name
    if target.exists():
        confirm_or_cancel(f"Replace existing {target}?", assume_yes)
    hub.download_run(name, config.output_dir)
    ok(f"fetched -> {target}")
    return ExitCode.OK


def _fetch_dataset(hub: Hub, name: str, assume_yes: bool, config: Config) -> ExitCode:
    archive = archive_path(name, config.dataset_dir)
    if archive.exists():
        confirm_or_cancel(f"Overwrite existing {archive}?", assume_yes)
    hub.download_archive(archive)
    ok(f"fetched -> {archive}")
    return unpack(str(archive), assume_yes, config)


def _describe_contents(repo_id: str, contents: RepoContents) -> str:
    if not contents.runs and not contents.datasets:
        return f"{repo_id} has no uploaded runs or datasets"
    lines = [f"runs: {', '.join(sorted(contents.runs))}"] if contents.runs else []
    lines += [f"datasets: {', '.join(sorted(contents.datasets))}"] if contents.datasets else []
    return "; ".join(lines)


def _fetch(name: str, assume_yes: bool, config: Config) -> ExitCode:
    with _explaining_hub_failures():
        hub = Hub.connect(config, write=False)
        contents = hub.contents()
        if name in contents.runs:
            return _fetch_run(hub, name, assume_yes, config)
        if name in contents.datasets:
            return _fetch_dataset(hub, name, assume_yes, config)
    raise CommandError(f"{name} not found in {hub.repo_id}", hint=_describe_contents(hub.repo_id, contents))


def fetch(name: str, assume_yes: bool, config: Config) -> ExitCode:
    name = name.strip().removesuffix(ARCHIVE_SUFFIX)
    if not _is_a_single_path_component(name):
        raise CommandError(f"invalid name: {name}")
    try:
        return _fetch(name, assume_yes, config)
    except KeyboardInterrupt:
        return _interrupted()
