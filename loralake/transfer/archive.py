import os
import shutil
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from ..core.console import byte_progress
from ..core.dataset import METADATA_FILE
from ..core.errors import LoralakeError
from ..core.files import PARTIAL_SUFFIX, replace_dir_on_same_filesystem, replaced_atomically

if sys.version_info >= (3, 14):
    import tarfile
    from compression import zstd
else:
    from backports import zstd
    from backports.zstd import tarfile

ARCHIVE_SUFFIX = ".tar.zst"
COMPRESSION_LEVEL = 10
UNFINISHED_FILE_SUFFIXES = (".part", PARTIAL_SUFFIX)
NOT_A_DIRECTORY_NAME = frozenset({"", ".", ".."})
CORRUPT_ARCHIVE_ERRORS = (tarfile.TarError, zstd.ZstdError, EOFError)
# tar 里的修改时间是浮点秒，精确不到纳秒；数据集里的缓存靠文件大小和纳秒修改时间认图片，差一点就全部失效
EXACT_MTIME_HEADER = "LORALAKE.mtime_ns"

type MemberEdit = Callable[[tarfile.TarInfo], tarfile.TarInfo]


class ArchiveError(LoralakeError):
    pass


@dataclass(frozen=True)
class PackedArchive:
    path: Path
    file_count: int
    original_bytes: int

    @property
    def packed_bytes(self) -> int:
        return self.path.stat().st_size


def archive_path(dataset_name: str, datasets_dir: Path) -> Path:
    return datasets_dir / f"{dataset_name}{ARCHIVE_SUFFIX}"


def find_archive(name_or_path: str, datasets_dir: Path) -> Path | None:
    candidates = [Path(name_or_path), datasets_dir / name_or_path, archive_path(name_or_path, datasets_dir)]
    return next((path for path in candidates if path.is_file()), None)


def _compression_options() -> dict[int, int]:
    parameter = zstd.CompressionParameter
    options: dict[int, int] = {parameter.compression_level: COMPRESSION_LEVEL, parameter.checksum_flag: 1}
    supports_threads = parameter.nb_workers.bounds()[1] > 0
    if supports_threads:
        options[parameter.nb_workers] = os.cpu_count() or 1
    return options


def _without_owner_and_with_exact_mtime_of(path: Path) -> MemberEdit:
    def edit(info: tarfile.TarInfo) -> tarfile.TarInfo:
        info.uid = info.gid = 0
        info.uname = info.gname = ""
        info.pax_headers = {EXACT_MTIME_HEADER: str(path.stat().st_mtime_ns)}
        return info
    return edit


def pack_dataset(dataset_dir: Path, archive: Path) -> PackedArchive:
    files = sorted(path for path in dataset_dir.rglob("*")
                   if path.is_file() and not path.name.endswith(UNFINISHED_FILE_SUFFIXES))
    total_bytes = sum(path.stat().st_size for path in files)
    archive.parent.mkdir(parents=True, exist_ok=True)
    with (replaced_atomically(archive) as partial, byte_progress() as progress,
          tarfile.open(partial, "w:zst", options=_compression_options()) as tar):
        task = progress.add_task("pack", total=total_bytes)
        for path in files:
            name_in_archive = f"{dataset_dir.name}/{path.relative_to(dataset_dir).as_posix()}"
            tar.add(path, arcname=name_in_archive, recursive=False,
                    filter=_without_owner_and_with_exact_mtime_of(path))
            progress.advance(task, path.stat().st_size)
    return PackedArchive(archive, len(files), total_bytes)


@contextmanager
def _reporting_corruption() -> Iterator[None]:
    try:
        yield
    except CORRUPT_ARCHIVE_ERRORS as e:
        raise ArchiveError(str(e)) from e


def packed_dataset_name(archive: Path) -> str:
    with _reporting_corruption(), tarfile.open(archive, "r|zst") as tar:
        first = tar.next()
    name = first.name.split("/", 1)[0] if first else ""
    if name in NOT_A_DIRECTORY_NAME:
        raise ArchiveError(f"{archive} is not a valid loralake dataset archive")
    return name


def _extract(archive: Path, dataset_name: str, target: Path) -> None:
    exact_mtime_of: dict[str, int] = {}

    def only_inside_dataset(member: tarfile.TarInfo, destination: str) -> tarfile.TarInfo | None:
        if not member.name.startswith(f"{dataset_name}/"):
            raise ArchiveError(f"unexpected path outside dataset in {archive}: {member.name}")
        checked = tarfile.data_filter(member, destination)
        if checked.isreg() and (mtime := checked.pax_headers.get(EXACT_MTIME_HEADER, "")).isdecimal():
            exact_mtime_of[checked.name] = int(mtime)
        return checked

    with (_reporting_corruption(), byte_progress() as progress,
          progress.wrap_file(archive.open("rb"), total=archive.stat().st_size, description="unpack") as compressed,
          tarfile.open(fileobj=compressed, mode="r|zst") as tar):
        tar.extractall(target, filter=only_inside_dataset)
    for name, mtime in exact_mtime_of.items():
        os.utime(target / name, ns=(mtime, mtime))


def unpack_dataset(archive: Path, dataset_name: str, datasets_dir: Path) -> Path:
    target = datasets_dir / dataset_name
    datasets_dir.mkdir(parents=True, exist_ok=True)
    staging = datasets_dir / f".{dataset_name}.unpacking"
    shutil.rmtree(staging, ignore_errors=True)
    try:
        _extract(archive, dataset_name, staging)
        extracted = staging / dataset_name
        if not (extracted / METADATA_FILE).exists():
            raise ArchiveError(f"{archive} is missing {METADATA_FILE}")
        replace_dir_on_same_filesystem(extracted, target)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
    return target

