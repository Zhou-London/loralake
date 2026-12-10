import os
import shutil
from pathlib import Path
from typing import Self

from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import logging as hub_logging
from huggingface_hub.utils.tqdm import disable_progress_bars

from ..core.background import BackgroundQueue
from ..core.config import Config
from ..core.console import info, status, warn
from .hub import Hub, HubError, describe_error, run_path_in_repo

SNAPSHOT_STAGING_DIR = ".hf-upload"
# 快照里小于这个大小的文件复制（train.log 等还在追加），更大的用硬链接（LoRA、训练状态写完就不再改）
SNAPSHOT_COPY_LIMIT = 64 << 20


def _hard_link_or_copy(source: Path, target: Path) -> None:
    if source.stat().st_size >= SNAPSHOT_COPY_LIMIT:
        try:
            os.link(source, target)
            return
        except OSError:
            pass
    shutil.copy2(source, target)


def _snapshot(source: Path, target: Path) -> None:
    # 上传的同时训练还在写 source（追加日志、删旧的训练状态），直接上传可能读到写了一半或者已经删掉的文件
    shutil.rmtree(target, ignore_errors=True)
    for directory, _, files in os.walk(source):
        relative = Path(directory).relative_to(source)
        (target / relative).mkdir(parents=True, exist_ok=True)
        for file in files:
            try:
                _hard_link_or_copy(Path(directory) / file, target / relative / file)
            except FileNotFoundError:  # 刚被删掉的旧训练状态
                pass


class AutoUploader:
    def __init__(self, hub: Hub, run_dir: Path, staging_root: Path) -> None:
        self.hub = hub
        self.run_dir = run_dir
        self.staging_root = staging_root
        self.staging = staging_root / run_dir.name
        self._labels: BackgroundQueue[str] = BackgroundQueue("auto-upload", self._upload_in_background,
                                                              keep_only_latest=True)

    @classmethod
    def connect(cls, config: Config, run_dir: Path) -> Self:
        try:
            hub = Hub.connect(config, write=True)
            hub.create_private_repo_if_missing()
        except (HubError, HfHubHTTPError, OSError) as e:
            raise HubError(describe_error(e), hint="pass --no-auto-upload to disable auto-upload") from e
        # huggingface_hub 自己的进度条和日志会打乱训练进度的显示
        disable_progress_bars()
        hub_logging.set_verbosity_error()  # type: ignore[no-untyped-call]
        return cls(hub, run_dir, config.output_dir / SNAPSHOT_STAGING_DIR)

    @property
    def url(self) -> str:
        return self.hub.url(run_path_in_repo(self.run_dir.name))

    def request(self, label: str) -> None:
        self._labels.put(label)

    def finish(self, label: str) -> bool:
        self._labels.discard_pending()
        if self._labels.is_busy:
            info("waiting for active auto-upload ...")
            self._labels.wait_until_idle()
        with status(f"uploading {label} ..."):
            return self._upload(label, will_retry_on_next_save=False)

    def _upload_in_background(self, label: str) -> None:
        self._upload(label, will_retry_on_next_save=True)

    def _upload(self, label: str, will_retry_on_next_save: bool) -> bool:
        try:
            _snapshot(self.run_dir, self.staging)
            self.hub.mirror_run(self.staging, self.run_dir.name, label)
            info(f"uploaded {label} -> {self.url}")
            return True
        except Exception as e:  # 后台线程里出错不能打断训练
            retry = "will retry on next save; " if will_retry_on_next_save else ""
            warn(f"auto-upload ({label}) failed: {e} ({retry}manual: llk --upload {self.run_dir.name})")
            return False
        finally:
            shutil.rmtree(self.staging, ignore_errors=True)
            if not any(self.staging_root.iterdir()):
                self.staging_root.rmdir()
