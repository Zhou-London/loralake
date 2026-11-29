"""llk --upload / --fetch：在 Hugging Face 上自己的私有仓库和本机之间传训练输出和数据集。

用 config 里的 HF_API_KEY，不需要浏览器登录（上传需要 write 权限）。仓库默认是 <用户名>/loralake
（私有 dataset 仓库，上传时不存在会自动创建），可用 HF_REPO 指定。仓库里的布局：

- output/<名字>/            训练输出整个目录（中断的训练带着训练状态，可以在别处续训）。上传时让仓库里的
                            这个目录和本地一致：本地已经删掉的文件（旧的训练状态等）在仓库里也删掉
- datasets/<名字>.tar.zst   数据集，上传前先 --pack，取回后自动 --unpack

训练中自动上传见 auto_upload.py。
"""

import os
import shutil
from collections.abc import Callable
from pathlib import Path

from huggingface_hub import HfApi, RepoFile, RepoFolder
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError
from rich.table import Table

from ..core.config import Config
from ..core.console import confirm, console
from ..core.dataset import resolve_dataset
from ..core.files import folder_size, human_size, replace_dir
from .archive import ARCHIVE_SUFFIX, pack, unpack

REPO_TYPE = "dataset"
DEFAULT_REPO_NAME = "loralake"
RUNS_DIR = "output"
DATASETS_DIR = "datasets"
TOKEN_URL = "https://huggingface.co/settings/tokens"
# 下载到一半的文件放在这里，重新运行同一命令时 huggingface_hub 会从断点继续
STAGING = ".hf-fetch"


class HubError(Exception):
    pass


class Hub:
    """连到自己的仓库：检查 token，确定仓库名。"""

    def __init__(self, config: Config, write: bool) -> None:
        if not config.hf_token:
            kind = "write" if write else "read 或 write"
            raise HubError(f"config 里没有 HF_API_KEY。在 {TOKEN_URL} 生成一个 {kind} 权限的 token 填进去")
        if config.proxy:
            os.environ.setdefault("HTTPS_PROXY", config.proxy)
            os.environ.setdefault("HTTP_PROXY", config.proxy)
        self.api = HfApi(token=config.hf_token)
        if config.hf_repo and not write:
            self.repo_id = config.hf_repo
            return
        info = self.api.whoami()
        role = ((info.get("auth") or {}).get("accessToken") or {}).get("role") or ""
        if write and role == "read":
            raise HubError(f"HF_API_KEY 是只读 token，上传需要 write 权限。在 {TOKEN_URL} 重新生成一个")
        self.repo_id = config.hf_repo or f"{info['name']}/{DEFAULT_REPO_NAME}"

    def url(self, path: str) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}/tree/main/{path}"

    def create_repo(self) -> None:
        self.api.create_repo(self.repo_id, repo_type=REPO_TYPE, private=True, exist_ok=True)

    def push_run(self, folder: Path, name: str, note: str = "") -> str:
        """把 folder 上传成仓库里的 output/<name>/，仓库里这个目录下本地没有的文件删掉；没有变化的文件不重复传。"""
        dest = f"{RUNS_DIR}/{name}"
        self.api.upload_folder(repo_id=self.repo_id, repo_type=REPO_TYPE, folder_path=folder, path_in_repo=dest,
                               delete_patterns="*", commit_message=f"Upload {dest}" + (f" ({note})" if note else ""))
        return self.url(dest)

    def push_file(self, file: Path, dest: str) -> None:
        self.api.upload_file(repo_id=self.repo_id, repo_type=REPO_TYPE, path_or_fileobj=file, path_in_repo=dest,
                             commit_message=f"Upload {dest}")

    def entries(self, folder: str) -> list[RepoFile | RepoFolder]:
        try:
            return list(self.api.list_repo_tree(self.repo_id, folder, repo_type=REPO_TYPE))
        except EntryNotFoundError:
            return []

    def names(self) -> tuple[set[str], set[str]]:
        """仓库里的训练输出名和数据集名。"""
        runs = {Path(entry.path).name for entry in self.entries(RUNS_DIR) if isinstance(entry, RepoFolder)}
        datasets = {Path(entry.path).name.removesuffix(ARCHIVE_SUFFIX) for entry in self.entries(DATASETS_DIR)
                    if isinstance(entry, RepoFile) and entry.path.endswith(ARCHIVE_SUFFIX)}
        return runs, datasets


def describe_error(error: Exception) -> str:
    if isinstance(error, HubError):
        return str(error)
    if isinstance(error, RepositoryNotFoundError):
        return "仓库不存在，或者 HF_API_KEY 没有访问权限。先用 llk --upload 上传过才会创建仓库"
    if isinstance(error, HfHubHTTPError):
        return f"Hugging Face 返回错误：{error}"
    return f"网络错误：{error}"


def _run(action: Callable[[], int]) -> int:
    """运行一个上传或取回的操作，出错时说明原因。"""
    try:
        return action()
    except (HubError, HfHubHTTPError) as e:
        console.print(f"[red]{describe_error(e)}")
    except OSError as e:
        console.print(f"[red]{describe_error(e)}。重新运行同一命令即可")
    except KeyboardInterrupt:
        console.print("\n[yellow]已中断，重新运行同一命令即可")
        return 130
    return 1


# ---- 上传 ----

def local_runs(config: Config) -> list[Path]:
    """output/ 下的训练输出（跳过 .hf-fetch 等隐藏目录）。"""
    if not config.output_dir.is_dir():
        return []
    return sorted(path for path in config.output_dir.iterdir() if path.is_dir() and not path.name.startswith("."))


def _upload_run(hub: Hub, run_dir: Path, yes: bool) -> int:
    dest = f"{RUNS_DIR}/{run_dir.name}"
    if not yes and not confirm(f"上传训练输出 {run_dir}（{human_size(folder_size(run_dir))}）到 {hub.repo_id} 的 {dest}/？"):
        return 1
    hub.create_repo()
    console.print(f"[green]已上传 → {hub.push_run(run_dir, run_dir.name)}")
    return 0


def _upload_all_runs(hub: Hub, runs: list[Path], yes: bool) -> int:
    sizes = {run: folder_size(run) for run in runs}
    table = Table(show_header=False, box=None, padding=(0, 2))
    for run in runs:
        table.add_row(run.name, human_size(sizes[run]))
    console.print(table)
    if not yes and not confirm(f"上传这 {len(runs)} 个训练输出（共 {human_size(sum(sizes.values()))}）到 "
                               f"{hub.repo_id} 的 {RUNS_DIR}/？没有变化的文件不会重复上传"):
        return 1
    hub.create_repo()
    failed = []
    for i, run in enumerate(runs, 1):
        console.print(f"[bold]({i}/{len(runs)}) {run.name}")
        try:
            hub.push_run(run, run.name)
        except (HfHubHTTPError, OSError) as e:
            console.print(f"[red]上传失败：{e}")
            failed.append(run.name)
    if failed:
        console.print(f"[red]{len(failed)} 个上传失败：{', '.join(failed)}。重新运行同一命令即可")
        return 1
    console.print(f"[green]已上传 → {hub.url(RUNS_DIR)}")
    return 0


def _upload_dataset(hub: Hub, dataset_dir: Path, yes: bool, config: Config) -> int:
    archive = config.dataset_dir / f"{dataset_dir.name}{ARCHIVE_SUFFIX}"
    dest = f"{DATASETS_DIR}/{archive.name}"
    if not yes and not confirm(f"把数据集 {dataset_dir.name} 打包上传到 {hub.repo_id} 的 {dest}？"):
        return 1
    if pack(str(dataset_dir), True, config) != 0:
        return 1
    hub.create_repo()
    hub.push_file(archive, dest)
    console.print(f"[green]已上传 → {hub.url(DATASETS_DIR)}")
    return 0


def _upload_one(name: str, yes: bool, config: Config) -> int:
    """名字先按 output/ 下的训练输出查找，找不到再按数据集查找。"""
    run_dir = config.output_dir / name
    is_run = name not in (".", "..") and "/" not in name and run_dir.is_dir()
    dataset_dir = None if is_run else resolve_dataset(name, config.dataset_dir)
    if not is_run and dataset_dir is None:
        console.print(f"[red]找不到训练输出 {run_dir} 或数据集 {name}")
        return 1

    def action() -> int:
        hub = Hub(config, write=True)
        if dataset_dir is None:
            return _upload_run(hub, run_dir, yes)
        return _upload_dataset(hub, dataset_dir, yes, config)

    return _run(action)


def upload(names: list[str], yes: bool, config: Config) -> int:
    """依次上传 names 里的训练输出或数据集；names 为空时上传 output/ 下的全部训练输出。"""
    if not names:
        if not (runs := local_runs(config)):
            console.print(f"[yellow]{config.output_dir} 下没有训练输出")
            return 1
        return _run(lambda: _upload_all_runs(Hub(config, write=True), runs, yes))
    exit_code = 0
    for name in names:
        exit_code = _upload_one(name, yes, config) or exit_code
    return exit_code


# ---- 取回 ----

def _fetch_run(hub: Hub, name: str, yes: bool, config: Config) -> int:
    target = config.output_dir / name
    if target.exists() and not yes and not confirm(f"{target} 已存在，用仓库里的版本替换？"):
        return 1
    staging = config.output_dir / STAGING
    hub.api.snapshot_download(hub.repo_id, repo_type=REPO_TYPE, allow_patterns=f"{RUNS_DIR}/{name}/**",
                              local_dir=staging)
    replace_dir(staging / RUNS_DIR / name, target)
    shutil.rmtree(staging, ignore_errors=True)
    console.print(f"[green]已下载 → {target}")
    return 0


def _fetch_dataset(hub: Hub, name: str, yes: bool, config: Config) -> int:
    archive = config.dataset_dir / f"{name}{ARCHIVE_SUFFIX}"
    if archive.exists() and not yes and not confirm(f"{archive} 已存在，覆盖？"):
        return 1
    staging = config.dataset_dir / STAGING
    downloaded = hub.api.hf_hub_download(hub.repo_id, f"{DATASETS_DIR}/{archive.name}", repo_type=REPO_TYPE,
                                         local_dir=staging)
    os.replace(downloaded, archive)
    shutil.rmtree(staging, ignore_errors=True)
    console.print(f"[green]已下载 → {archive}")
    return unpack(str(archive), yes, config)


def _print_available(repo_id: str, runs: set[str], datasets: set[str]) -> None:
    if not runs and not datasets:
        console.print(f"[dim]{repo_id} 里还没有上传过的内容")
        return
    if runs:
        console.print(f"[dim]训练输出: {', '.join(sorted(runs))}")
    if datasets:
        console.print(f"[dim]数据集: {', '.join(sorted(datasets))}")


def fetch(name: str, yes: bool, config: Config) -> int:
    """取回仓库里的训练输出或数据集（数据集取回后自动解压）。"""
    name = name.strip().removesuffix(ARCHIVE_SUFFIX)
    if not name or name in (".", "..") or "/" in name:
        console.print(f"[red]无效的名字：{name}")
        return 1

    def action() -> int:
        hub = Hub(config, write=False)
        runs, datasets = hub.names()
        if name in runs:
            return _fetch_run(hub, name, yes, config)
        if name in datasets:
            return _fetch_dataset(hub, name, yes, config)
        console.print(f"[red]{hub.repo_id} 里没有训练输出或数据集 {name}")
        _print_available(hub.repo_id, runs, datasets)
        return 1

    return _run(action)
