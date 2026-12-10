import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple, Self

from huggingface_hub import HfApi, RepoFile, RepoFolder
from huggingface_hub.errors import EntryNotFoundError, HfHubHTTPError, RepositoryNotFoundError

from ..core.config import Config
from ..core.errors import LoralakeError
from ..core.files import replace_dir_on_same_filesystem
from .archive import ARCHIVE_SUFFIX

REPO_TYPE = "dataset"
DEFAULT_REPO_NAME = "loralake"
RUNS_DIR = "output"
DATASETS_DIR = "datasets"
TOKEN_URL = "https://huggingface.co/settings/tokens"
READ_ONLY_ROLE = "read"
# 下载到一半的文件放在这里，重新运行同一命令时 huggingface_hub 会从断点继续
FETCH_STAGING_DIR = ".hf-fetch"


class HubError(LoralakeError):
    pass


class RepoContents(NamedTuple):
    runs: set[str]
    datasets: set[str]


def run_path_in_repo(run_name: str) -> str:
    return f"{RUNS_DIR}/{run_name}"


def archive_path_in_repo(archive_name: str) -> str:
    return f"{DATASETS_DIR}/{archive_name}"


def _token_role(account: dict[str, dict[str, dict[str, str]]]) -> str:
    return ((account.get("auth") or {}).get("accessToken") or {}).get("role") or ""


@dataclass(frozen=True)
class Hub:
    api: HfApi
    repo_id: str

    @classmethod
    def connect(cls, config: Config, write: bool) -> Self:
        if not config.hf_token:
            kind = "write" if write else "read or write"
            raise HubError(f"missing HF_API_KEY in config (create a {kind} token at {TOKEN_URL})")
        if config.proxy:
            os.environ.setdefault("HTTPS_PROXY", config.proxy)
            os.environ.setdefault("HTTP_PROXY", config.proxy)
        api = HfApi(token=config.hf_token)
        if config.hf_repo and not write:
            return cls(api, config.hf_repo)
        account = api.whoami()
        if write and _token_role(account) == READ_ONLY_ROLE:
            raise HubError(f"HF_API_KEY is read-only; upload requires write access ({TOKEN_URL})")
        return cls(api, config.hf_repo or f"{account['name']}/{DEFAULT_REPO_NAME}")

    def url(self, path: str) -> str:
        return f"https://huggingface.co/datasets/{self.repo_id}/tree/main/{path}"

    def create_private_repo_if_missing(self) -> None:
        self.api.create_repo(self.repo_id, repo_type=REPO_TYPE, private=True, exist_ok=True)

    def mirror_run(self, folder: Path, run_name: str, note: str = "") -> str:
        path_in_repo = run_path_in_repo(run_name)
        self.api.upload_folder(
            repo_id=self.repo_id, repo_type=REPO_TYPE, folder_path=folder, path_in_repo=path_in_repo,
            delete_patterns="*", commit_message=f"Upload {path_in_repo}" + (f" ({note})" if note else ""))
        return self.url(path_in_repo)

    def upload_archive(self, archive: Path) -> None:
        path_in_repo = archive_path_in_repo(archive.name)
        self.api.upload_file(repo_id=self.repo_id, repo_type=REPO_TYPE, path_or_fileobj=archive,
                             path_in_repo=path_in_repo, commit_message=f"Upload {path_in_repo}")

    def download_run(self, run_name: str, output_dir: Path) -> Path:
        staging = output_dir / FETCH_STAGING_DIR
        self.api.snapshot_download(self.repo_id, repo_type=REPO_TYPE,
                                   allow_patterns=f"{run_path_in_repo(run_name)}/**", local_dir=staging)
        target = output_dir / run_name
        replace_dir_on_same_filesystem(staging / RUNS_DIR / run_name, target)
        shutil.rmtree(staging, ignore_errors=True)
        return target

    def download_archive(self, archive: Path) -> None:
        staging = archive.parent / FETCH_STAGING_DIR
        downloaded = self.api.hf_hub_download(self.repo_id, archive_path_in_repo(archive.name),
                                              repo_type=REPO_TYPE, local_dir=staging)
        os.replace(downloaded, archive)
        shutil.rmtree(staging, ignore_errors=True)

    def _entries(self, folder: str) -> list[RepoFile | RepoFolder]:
        try:
            return list(self.api.list_repo_tree(self.repo_id, folder, repo_type=REPO_TYPE))
        except EntryNotFoundError:
            return []

    def contents(self) -> RepoContents:
        runs = {Path(entry.path).name for entry in self._entries(RUNS_DIR) if isinstance(entry, RepoFolder)}
        datasets = {Path(entry.path).name.removesuffix(ARCHIVE_SUFFIX) for entry in self._entries(DATASETS_DIR)
                    if isinstance(entry, RepoFile) and entry.path.endswith(ARCHIVE_SUFFIX)}
        return RepoContents(runs, datasets)


def describe_error(error: Exception) -> str:
    if isinstance(error, HubError):
        return str(error)
    if isinstance(error, RepositoryNotFoundError):
        return "repository not found or HF_API_KEY lacks access (run llk --upload first to create it)"
    if isinstance(error, HfHubHTTPError):
        return f"Hugging Face error: {error}"
    return f"network error: {error}"
