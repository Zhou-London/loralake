from ..core.config import Config
from ..core.console import confirm_or_cancel, console
from ..core.dataset import require_dataset
from ..core.errors import CommandError, ExitCode
from ..core.files import human_size
from ..transfer.archive import (
    ArchiveError,
    archive_path,
    find_archive,
    pack_dataset,
    packed_dataset_name,
    unpack_dataset,
)


def pack(name_or_path: str, assume_yes: bool, config: Config) -> ExitCode:
    dataset_dir = require_dataset(name_or_path, config.dataset_dir)
    archive = archive_path(dataset_dir.name, config.dataset_dir)
    if archive.exists():
        confirm_or_cancel(f"{archive} 已存在，覆盖？", assume_yes)
    packed = pack_dataset(dataset_dir, archive)
    ratio = packed.packed_bytes / max(packed.original_bytes, 1)
    console.print(f"[green]已打包 {packed.file_count} 个文件 → {archive}")
    console.print(f"[dim]{human_size(packed.original_bytes)} → {human_size(packed.packed_bytes)}（{ratio:.0%}）")
    return ExitCode.OK


def unpack(name_or_path: str, assume_yes: bool, config: Config) -> ExitCode:
    archive = find_archive(name_or_path, config.dataset_dir)
    if archive is None:
        raise CommandError(f"找不到压缩包 {name_or_path}")
    try:
        name = packed_dataset_name(archive)
        target = config.dataset_dir / name
        if target.exists():
            confirm_or_cancel(f"{target} 已存在，用压缩包里的内容替换？", assume_yes)
        unpack_dataset(archive, name, config.dataset_dir)
    except ArchiveError as e:
        raise CommandError(f"解压失败：{e}") from e
    file_count = sum(1 for path in target.rglob("*") if path.is_file())
    console.print(f"[green]已解压 {file_count} 个文件 → {target}")
    return ExitCode.OK
