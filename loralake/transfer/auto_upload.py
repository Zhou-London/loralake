"""训练时自动上传（预设的 auto_upload / --auto-upload）：每次保存后在后台把训练输出同步到仓库。"""

import os
import shutil
import threading
from pathlib import Path

from huggingface_hub.errors import HfHubHTTPError
from huggingface_hub.utils import disable_progress_bars, logging as hub_logging

from ..core.config import Config
from ..core.console import console
from .hub import RUNS_DIR, Hub, HubError, describe_error

# 上传前先把训练输出的快照放在 output/ 下的这个目录里，上传完删掉
STAGING = ".hf-upload"
# 快照里小于这个大小的文件复制（train.log 等还在追加），更大的用硬链接（LoRA、训练状态写完就不再改）
SNAPSHOT_COPY_LIMIT = 64 << 20


def _snapshot(source: Path, target: Path) -> None:
    """把 source 的当前内容做成 target 下的快照。上传的同时训练还在写 source（追加日志、删旧的训练状态），
    直接上传 source 可能读到写了一半或者已经删掉的文件。"""
    shutil.rmtree(target, ignore_errors=True)
    for directory, _, files in os.walk(source):
        relative = Path(directory).relative_to(source)
        (target / relative).mkdir(parents=True, exist_ok=True)
        for file in files:
            src, dst = Path(directory) / file, target / relative / file
            try:
                if src.stat().st_size >= SNAPSHOT_COPY_LIMIT:
                    try:
                        os.link(src, dst)
                        continue
                    except OSError:
                        pass
                shutil.copy2(src, dst)
            except FileNotFoundError:  # 刚被删掉的旧训练状态
                pass


class AutoUploader:
    """训练时每保存一次（LoRA 和训练状态），就在后台把训练输出目录同步到仓库的 output/<名字>/，不耽误训练。

    同一时间只传一份；上一次还没传完又保存了，就等它传完再传最新的。上传失败只提示，下次保存时会重新同步。
    """

    def __init__(self, config: Config, run_dir: Path) -> None:
        self.hub = Hub(config, write=True)
        self.hub.create_repo()
        self.run_dir = run_dir
        self.staging = config.output_dir / STAGING / run_dir.name
        self._lock = threading.Lock()
        self._pending: str | None = None
        self._thread: threading.Thread | None = None
        # huggingface_hub 自己的进度条和日志会打乱训练进度的显示
        disable_progress_bars()
        hub_logging.set_verbosity_error()

    @classmethod
    def connect(cls, config: Config, run_dir: Path) -> "AutoUploader | None":
        """连接失败时打印原因并返回 None。"""
        try:
            return cls(config, run_dir)
        except (HubError, HfHubHTTPError, OSError) as e:
            console.print(f"[red]{describe_error(e)}")
        console.print("[dim]不需要自动上传时用 --no-auto-upload")
        return None

    @property
    def url(self) -> str:
        return self.hub.url(f"{RUNS_DIR}/{self.run_dir.name}")

    def request(self, label: str) -> None:
        """在后台上传，label 是这次保存的说明（如「第 4 个 epoch」）。"""
        with self._lock:
            self._pending = label
            if self._thread is None:
                self._thread = threading.Thread(target=self._work, name="auto-upload", daemon=True)
                self._thread.start()

    def finish(self, label: str) -> bool:
        """训练结束后调用：等后台的上传结束，再把最终结果同步上去。"""
        with self._lock:
            self._pending = None
            thread = self._thread
        if thread is not None:
            console.print("[dim]等待正在进行的自动上传 ...")
            thread.join()
        with console.status(f"正在上传{label} ..."):
            return self._push(label, final=True)

    def _work(self) -> None:
        while True:
            with self._lock:
                label, self._pending = self._pending, None
                if label is None:
                    self._thread = None
                    return
            self._push(label)

    def _push(self, label: str, final: bool = False) -> bool:
        try:
            _snapshot(self.run_dir, self.staging)
            self.hub.push_run(self.staging, self.run_dir.name, label)
            console.print(f"[dim]已上传{label} → {self.url}")
            return True
        except Exception as e:  # 后台线程里出错不能打断训练
            retry = "" if final else "下次保存后会再试，"
            console.print(f"[yellow]自动上传（{label}）失败：{e}。{retry}也可以运行 llk --upload {self.run_dir.name}")
            return False
        finally:
            shutil.rmtree(self.staging, ignore_errors=True)
            try:
                self.staging.parent.rmdir()  # 没有别的训练在用时，把空的 .hf-upload 也删掉
            except OSError:
                pass
