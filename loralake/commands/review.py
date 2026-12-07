import asyncio
from dataclasses import replace
from pathlib import Path

from rich.progress import BarColumn, MofNCompleteColumn, Progress, TextColumn, TimeRemainingColumn

from ..core.config import Config
from ..core.console import byte_progress, console, print_error
from ..core.dataset import Record, available_records, record_parents, require_dataset
from ..core.errors import CommandError, ExitCode
from ..core.net import RemoteFile, RequestError, download_verified, make_client
from ..download.booru import BooruError, Danbooru
from ..preprocess.aesthetic import AestheticError, QualityTags, images_without_aesthetic_score, score_new_images
from ..preprocess.aesthetic import model_files_to_download as aesthetic_files_to_download
from ..preprocess.curation import REVIEW_FILE, BucketOptions, Curation, SelectOptions
from ..preprocess.lookalike import MODEL, LookalikeError, embed_new_images, images_without_embedding, model_path
from ..preprocess.missing_tags import MissingTags, predicted_names_not_checked_yet, record_current_names
from ..preprocess.review import ReviewSession, bind_to_first_free_port
from ..preprocess.selection import find_duplicates, is_excluded, with_curated_tags
from ..preprocess.tagger import TaggerError, images_without_prediction, model_files_to_download, predict_new_images
from ..presets import Preset
from .preprocess import what_does_not_fill_a_batch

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


def _score_aesthetics_of_new_images(dataset_dir: Path, config: Config) -> None:
    paths = _image_paths(dataset_dir)
    if not images_without_aesthetic_score(dataset_dir, paths):
        return
    try:
        if to_download := aesthetic_files_to_download(config.cache_dir):
            asyncio.run(_download("美学打分模型", to_download, config))
        with _image_progress() as progress:
            scoring = progress.add_task("美学打分", total=None)
            score_new_images(dataset_dir, paths, config.cache_dir,
                             lambda scored, total: progress.update(scoring, completed=scored, total=total))
    except (AestheticError, RequestError) as e:
        print_error(e)
        console.print("[yellow]没打完分的图片这次不加质量词")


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


def _on_or_off(on: bool) -> str:
    return "开" if on else "关"


def _with_conditions_of_the_last_review(dataset_dir: Path, preset: Preset,
                                        given_on_command_line: frozenset[str]) -> Preset:
    reviewed_with = Curation.load(dataset_dir).reviewed_with
    if reviewed_with is None:
        return preset
    # 这两项在页面上可以改，改过的记在 review.json 里；预设里的只在第一次 --review 时用
    in_preset = preset.select
    include = in_preset.include_images if "include_images" in given_on_command_line else reviewed_with.include_images
    exclude = in_preset.exclude_images if "exclude_images" in given_on_command_line else reviewed_with.exclude_images
    if ignored := [name for name, kept, written in (("include_images", include, in_preset.include_images),
                                                    ("exclude_images", exclude, in_preset.exclude_images))
                   if kept != written]:
        console.print(f"[yellow]{'、'.join(ignored)} 沿用上次在页面上定的，预设里的不生效；"
                      "在页面上改，或用命令行选项覆盖")
    return replace(preset, select=replace(in_preset, include_images=include, exclude_images=exclude))


def _print_options(options: SelectOptions, include_quality: bool = False) -> None:
    including = ", ".join(sorted(options.include_images)) or "不限"
    excluding = ", ".join(sorted(options.exclude_images)) or "无"
    size_limit = f"最小尺寸 {options.min_size}px；" if options.min_size > 0 else ""
    console.print(f"筛选条件: 只包含 {including}；排除 {excluding}；{size_limit}去重 {_on_or_off(options.dedup)}，"
                  f"补标 {_on_or_off(options.add_missing_tags)}，美学打分 {_on_or_off(include_quality)}")


def _print_buckets(session: ReviewSession) -> None:
    buckets = session.buckets
    not_filling = what_does_not_fill_a_batch(buckets)
    dropped = f"[yellow]{not_filling}，可以在页面的「分桶」里调整[/]" if not_filling else "不丢图"
    console.print(f"分桶: batch {buckets.batch_size}，每个 epoch 每张图用 {buckets.uses_of_each_image_in_an_epoch} 次，"
                  f"{len(buckets.aspect_ratios)} 种宽高比，{dropped}")


def _start_session(dataset_dir: Path, preset: Preset, config: Config) -> ReviewSession:
    options, settings = preset.select, preset.train
    records = available_records(dataset_dir)
    curation = Curation.load(dataset_dir)
    missing_tags = MissingTags.of(dataset_dir, curation)
    quality_tags = QualityTags.of(
        dataset_dir, preset.caption.quality_tags, preset.caption.include_quality, curation,
        preset.caption.quality_thresholds,
    )
    with console.status("正在查重和分桶 ..."):
        curated = [with_curated_tags(record, options, missing_tags, quality_tags) for record in records]
        excluded_keys = {record.key for record in curated if is_excluded(record, options, dataset_dir)}
        dedup = find_duplicates(dataset_dir, curated, excluded_keys, curation, options)
        default_buckets = BucketOptions(
            max_buckets=settings.dataset.max_buckets,
            min_bucket_size=settings.dataset.min_bucket_size,
            ar_buckets=settings.dataset.ar_buckets,
        )
        session = ReviewSession(dataset_dir, records, dedup, missing_tags,
                                config.derived_dir / dataset_dir.name / THUMBNAIL_DIR, options,
                                settings.batch_size, settings.repeats.uses_of_each_image,
                                settings.dataset.resolutions, default_buckets=default_buckets,
                                quality_tags=quality_tags)
    _print_options(options, preset.caption.include_quality)
    console.print(f"数据集: {dataset_dir}（{len(session.records):,} 张，排除 {session.excluded_count:,} 张）")
    if dedup is not None:
        console.print(f"像素相同的 {len(dedup.auto_dropped):,} 张已自动去除，"
                      f"疑似重复 {len(dedup.groups):,} 组，其中 {len(dedup.pending):,} 组待确认")
    _print_buckets(session)
    return session


def review(dataset: str, preset: Preset, given_on_command_line: frozenset[str], port: int,
           config: Config) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    if not available_records(dataset_dir):
        raise CommandError("没有可用的图片")
    preset = _with_conditions_of_the_last_review(dataset_dir, preset, given_on_command_line)
    options = preset.select
    if options.dedup:
        _record_parent_posts(dataset_dir, config)
        _embed_new_images(dataset_dir, config)
    if options.add_missing_tags:
        _predict_tags_of_new_images(dataset_dir, config)
        _check_predicted_tag_names(dataset_dir, config)
    if preset.caption.include_quality:
        _score_aesthetics_of_new_images(dataset_dir, config)
    session = _start_session(dataset_dir, preset, config)
    try:
        server = bind_to_first_free_port(port, session)
    except OSError as e:
        raise CommandError(f"无法启动审核页面: {e}") from e
    session.remember_options()

    console.print(f"在浏览器中打开 [bold]http://localhost:{server.port}/[/]")
    console.print(f"[dim]修改实时保存到 {dataset_dir / REVIEW_FILE}，完成后按 Ctrl+C 退出；"
                  f"llk -t {dataset_dir.name} 用的就是这里留下的图片")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    kept, curation = session.kept_count, session.curation
    edited_keys = (curation.edited_tags.keys() | curation.edited_quality.keys()) & session.records.keys()
    console.print(f"\n保留 {kept:,} 张，排除 {session.excluded_count:,} 张，"
                  f"丢弃 {len(curation.dropped_keys & session.records.keys()):,} 张，"
                  f"改过 tag 的 {len(edited_keys):,} 张，"
                  f"补标里不要的 {sum(map(len, curation.rejected_tags.values())):,} 个，"
                  f"疑似重复还有 {len(session.unsettled_groups):,} 组待确认")
    _print_buckets(session)
    return ExitCode.OK
