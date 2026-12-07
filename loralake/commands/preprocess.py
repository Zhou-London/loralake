import random
from dataclasses import asdict, replace
from pathlib import Path

from rich.text import Text

from ..core.buckets import BucketPlan
from ..core.config import Config
from ..core.console import console
from ..core.dataset import available_records, require_dataset
from ..core.errors import CommandError, ExitCode
from ..preprocess.aesthetic import QualityTags
from ..preprocess.anima import anima_caption, materialize_anima_view
from ..preprocess.curation import Curation, SelectOptions
from ..preprocess.selection import Selection, select_and_dedup
from ..presets import Preset
from ..train import diffpipe

VIEW_NAME = "anima"


def training_view_dir(dataset_dir: Path, config: Config) -> Path:
    return config.derived_dir / dataset_dir.name / VIEW_NAME


def _print_selection(dataset_dir: Path, available: int, selection: Selection) -> None:
    console.print(f"数据集: {dataset_dir} (共 {available:,} 张，选用 {len(selection.records):,} 张)")
    if selection.excluded_count:
        reasons = [f"{reason} {'，'.join(f'{tag} {count:,}' for tag, count in images_by_tag.most_common())}"
                   for reason, images_by_tag in (("命中", selection.hits_by_tag),
                                                 ("没有", selection.images_without_required_tag)) if images_by_tag]
        console.print(f"排除 {selection.excluded_count:,} 张（{'；'.join(reasons)}）")
    if selection.dropped_count or selection.edited_count:
        console.print(f"人工整理: 丢弃 {selection.dropped_count:,} 张，改过 tag 的 {selection.edited_count:,} 张")
    if selection.images_without_predicted_tags:
        console.print(f"[yellow]{selection.images_without_predicted_tags:,} 张还没有补标，caption 里只有原来的 tag: "
                      f"llk --review {dataset_dir.name}")
    if selection.images_without_quality_score:
        console.print(f"[yellow]{selection.images_without_quality_score:,} 张还没有美学评分，caption 里不加质量词: "
                      f"llk --review {dataset_dir.name}")
    if (dedup := selection.dedup) is None:
        return
    if dedup.auto_dropped:
        console.print(f"去重: 像素相同自动去除 {len(dedup.auto_dropped):,} 张")
    if pending := dedup.pending:
        images = sum(len(group.keys) for group in pending)
        console.print(f"[yellow]{len(pending):,} 组疑似重复（{images:,} 张）待确认，确认前全部保留: "
                      f"llk --review {dataset_dir.name}")


def what_does_not_fill_a_batch(buckets: BucketPlan) -> str | None:
    if not buckets.dropped:
        return None
    if buckets.uses_of_each_image_in_an_epoch == 1:
        return f"{buckets.dropped:,} 张凑不满 batch、训练时用不上"
    return f"每个 epoch 有 {buckets.dropped:,} 次凑不满 batch 被截掉（有的图少用几次）"


def with_options_of_the_last_review(dataset_dir: Path, preset: Preset) -> Preset:
    curation = Curation.load(dataset_dir)
    if (reviewed_with := curation.reviewed_with) is not None:
        given = asdict(preset.select)
        if different := [name for name, value in asdict(reviewed_with).items() if value != given[name]]:
            console.print(f"[yellow]筛选条件沿用 --review 时的，预设和命令行里的 {'、'.join(different)} 不生效；"
                          f"要改就重新运行 llk --review {dataset_dir.name}")
        preset = replace(preset, select=reviewed_with)
    if (buckets := curation.bucket_options) is not None:
        ds = preset.train.dataset
        updated_ds = replace(ds, max_buckets=buckets.max_buckets, min_bucket_size=buckets.min_bucket_size,
                             ar_buckets=buckets.ar_buckets)
        if updated_ds != ds:
            console.print(f"[yellow]分桶设置沿用 --review 页面上调整过的，预设和命令行里的分桶参数不生效；"
                          f"要改就重新运行 llk --review {dataset_dir.name}")
            preset = replace(preset, train=replace(preset.train, dataset=updated_ds))
    return preset


def select_images(dataset_dir: Path, options: SelectOptions,
                  quality_tags: QualityTags | None = None) -> Selection:
    available = available_records(dataset_dir)
    with console.status("正在查重 ..."):
        selection = select_and_dedup(dataset_dir, available, options, quality_tags)
    _print_selection(dataset_dir, len(available), selection)
    if not selection.records:
        raise CommandError("没有可用的图片")
    return selection


def preprocess(dataset: str, preset: Preset, preview_count: int, output: Path | None, config: Config) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    preset = with_options_of_the_last_review(dataset_dir, preset)
    quality_tags = QualityTags.of(
        dataset_dir, preset.caption.quality_tags, preset.caption.include_quality,
        thresholds=preset.caption.quality_thresholds,
    )
    selection = select_images(dataset_dir, preset.select, quality_tags)

    console.print()
    for record in random.sample(selection.records, min(preview_count, len(selection.records))):
        raw_quality = None if quality_tags is None else quality_tags.raw_for(record)
        console.print(Text(record.file, style="bold"))
        console.print(Text(anima_caption(record, preset.caption, quality_tag=raw_quality)))
        console.print()
    if missing_year := sum(record.year is None for record in selection.records):
        console.print(f"[yellow]{missing_year:,} 张缺少发布时间（旧版下载器的数据），不会生成年份 tag")

    if output is None:
        view_dir = training_view_dir(dataset_dir, config)
        console.print(f"[dim]以上为预览。生成训练视图: llk --preprocess {dataset} --output {view_dir}")
        return ExitCode.OK
    with console.status("正在生成视图 ..."), diffpipe.exclusive_view_access(output) as acquired:
        if not acquired:
            raise CommandError(f"另一个训练正在使用 {output}，训练结束前不能更新该视图")
        summary = materialize_anima_view(dataset_dir, selection.records, output, preset.caption,
                                         quality_tags=quality_tags)
    console.print(f"[green]视图已生成: {summary.path}")
    console.print(f"  {summary.images:,} 张图片（新建硬链接 {summary.linked:,}，复制 {summary.copied:,}），"
                  f"更新 caption {summary.captions_written:,} 个，清理过期文件 {summary.removed:,} 个")
    return ExitCode.OK
