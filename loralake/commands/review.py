import asyncio
from pathlib import Path

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from ..core.config import Config
from ..core.console import byte_progress, console, print_error
from ..core.dataset import Record, available_records, record_parents, require_dataset
from ..core.errors import CommandError, ExitCode
from ..core.net import RemoteFile, RequestError, download_verified, make_client
from ..download.booru import BooruError, Danbooru
from ..preprocess.curation import REVIEW_FILE, Curation
from ..preprocess.dedup import deduplicate
from ..preprocess.lookalike import MODEL, LookalikeError, embed_new_images, images_without_embedding, model_path
from ..preprocess.missing_tags import MissingTags, predicted_names_not_checked_yet, record_current_names
from ..preprocess.review import ReviewSession, bind_to_first_free_port
from ..preprocess.tagger import TaggerError, images_without_prediction, model_files_to_download, predict_new_images

THUMBNAIL_DIR = ".thumbs"


async def _parents_not_yet_recorded(records: list[Record], config: Config) -> dict[str, int | None]:
    async with make_client(config) as client:
        return await Danbooru(client, config).parents_not_yet_recorded(records)


def _record_parent_posts(dataset_dir: Path, config: Config) -> None:
    records = available_records(dataset_dir)
    if all(record.parent_is_recorded for record in records):
        return
    try:
        with console.status("正在向 Danbooru 查询父子帖关系 ..."):
            parent_of = asyncio.run(_parents_not_yet_recorded(records, config))
    except (BooruError, RequestError) as e:
        console.print(f"[yellow]没查到父子帖关系（{e}），这次不按父子帖归组")
        return
    record_parents(dataset_dir, parent_of)


async def _download(what: str, files: dict[Path, RemoteFile], config: Config) -> None:
    with byte_progress() as progress:
        async with make_client(config) as client:
            for target, remote in files.items():
                download = progress.add_task(f"下载{what}", total=None)
                await download_verified(
                    client, remote, target,
                    lambda received, total: progress.update(download, completed=received, total=total or None))


def _image_progress() -> Progress:
    return Progress(TextColumn("[bold]{task.description}"), BarColumn(), MofNCompleteColumn(), TimeRemainingColumn(),
                    console=console)


def _image_paths(dataset_dir: Path) -> dict[str, Path]:
    return {record.key: dataset_dir / record.file for record in available_records(dataset_dir)}


def _embed_new_images(dataset_dir: Path, config: Config) -> None:
    paths = _image_paths(dataset_dir)
    if not images_without_embedding(dataset_dir, paths):
        return
    model_file = model_path(config.cache_dir)
    try:
        if not model_file.exists():
            asyncio.run(_download("查重模型", {model_file: MODEL}, config))
        with _image_progress() as progress:
            embedding = progress.add_task("提取画面特征", total=None)
            embed_new_images(dataset_dir, paths, model_file,
                             lambda embedded, total: progress.update(embedding, completed=embedded, total=total))
    except (LookalikeError, RequestError) as e:
        print_error(e)
        console.print("[yellow]这次不按画面特征找相似的图片")


def _predict_tags_of_new_images(dataset_dir: Path, config: Config) -> None:
    paths = _image_paths(dataset_dir)
    if not images_without_prediction(dataset_dir, paths):
        return
    try:
        if to_download := model_files_to_download(config.cache_dir):
            asyncio.run(_download("打标模型", to_download, config))
        with _image_progress() as progress:
            predicting = progress.add_task("补标", total=None)
            predict_new_images(dataset_dir, paths, config.cache_dir,
                               lambda predicted, total: progress.update(predicting, completed=predicted, total=total))
    except (TaggerError, RequestError) as e:
        print_error(e)
        console.print("[yellow]没补完的图片这次只用原来的 tag")


async def _current_names(tags: list[str], config: Config) -> dict[str, str | None]:
    async with make_client(config) as client:
        return await Danbooru(client, config).current_tag_names(tags)


def _check_predicted_tag_names(dataset_dir: Path, config: Config) -> None:
    unchecked = predicted_names_not_checked_yet(dataset_dir, available_records(dataset_dir))
    if not unchecked:
        return
    try:
        with console.status("正在向 Danbooru 核对补上的 tag 是否已经改名 ..."):
            record_current_names(dataset_dir, asyncio.run(_current_names(unchecked, config)))
    except (BooruError, RequestError) as e:
        console.print(f"[yellow]没能核对补上的 tag 是否已经改名（{e}），这次按模型给的名字用")


def review(dataset: str, port: int, config: Config) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    if not available_records(dataset_dir):
        raise CommandError("没有可用的图片")
    _record_parent_posts(dataset_dir, config)
    _embed_new_images(dataset_dir, config)
    _predict_tags_of_new_images(dataset_dir, config)
    _check_predicted_tag_names(dataset_dir, config)
    records = available_records(dataset_dir)
    curation = Curation.load(dataset_dir)
    with console.status("正在查重 ..."):
        dedup = deduplicate(dataset_dir, [curation.with_edited_tags(record) for record in records],
                            curation.confirmed_pairs, curation.dropped_keys)
    session = ReviewSession(dataset_dir, records, dedup, MissingTags.of(dataset_dir, curation),
                            config.derived_dir / dataset_dir.name / THUMBNAIL_DIR)
    try:
        server = bind_to_first_free_port(port, session)
    except OSError as e:
        raise CommandError(f"无法启动审核页面: {e}") from e

    console.print(f"数据集: {dataset_dir}（{len(session.records):,} 张，"
                  f"像素相同的 {len(dedup.auto_dropped):,} 张已自动去除）")
    console.print(f"疑似重复 {len(dedup.groups):,} 组，其中 {len(dedup.pending):,} 组待确认")
    console.print(f"在浏览器中打开 [bold]http://localhost:{server.port}/[/]")
    console.print(f"[dim]修改实时保存到 {dataset_dir / REVIEW_FILE}，完成后按 Ctrl+C 退出")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    kept = session.kept_count
    console.print(f"\n保留 {kept:,} 张，丢弃 {len(session.records) - kept:,} 张，"
                  f"改过 tag 的 {len(curation.edited_tags):,} 张，"
                  f"补标里不要的 {sum(map(len, curation.rejected_tags.values())):,} 个，"
                  f"疑似重复还有 {len(session.unsettled_groups):,} 组待确认")
    return ExitCode.OK
