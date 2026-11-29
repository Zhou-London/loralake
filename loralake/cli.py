"""llk 的命令行。只有一个命令：用一个「操作」选项（-d、-t、--review 等）决定做什么，其余选项是它的参数。"""

import asyncio
from collections.abc import Coroutine
from dataclasses import replace
from pathlib import Path
from typing import Annotated, Any, Optional

import click
import typer

from .core.config import Config
from .core.console import console
from .download.commands import download, search
from .preprocess.commands import preprocess
from .preprocess.review import DEFAULT_PORT, review
from .preprocess.tags import canonical_tags
from .presets import Preset, PresetError, load_preset
from .train.commands import resume, train
from .transfer.archive import pack, unpack
from .transfer.hub import fetch, upload

DEFAULT_SEARCH_LIMIT = 10
DEFAULT_PREVIEW_SAMPLES = 5
# 续训沿用 run.json 里的设置，这些选项不能再指定（--auto-upload 是唯一能改的）
RESUME_FIXED = frozenset({"preset_name", "trigger", "remove_tags", "exclude_images", "name", "rank", "learning_rate",
                          "epochs", "batch_size", "resolution", "save_every", "gradient_checkpointing", "dedup"})

# --help 里的分组
ACTION = "操作（一次只能用一个）"
COMMON = "通用选项"
DOWNLOAD = "下载和搜索（-d / -s）"
PREPROCESS = "预处理（-p），训练时同样适用"
TRAIN = "训练（-t）"

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_show_locals=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def run_async(command: Coroutine[Any, Any, int]) -> int:
    try:
        return asyncio.run(command)
    except KeyboardInterrupt:
        console.print("\n[yellow]已中断，重新运行同一命令可继续下载")
        return 130


def given(**values: Any) -> dict[str, Any]:
    return {key: value for key, value in values.items() if value is not None}


def tag_list(value: str | None) -> frozenset[str] | None:
    return None if value is None else canonical_tags(value.split(","))


def read_preset(name: str | None) -> Preset:
    try:
        preset = load_preset(name)
    except PresetError as e:
        console.print(f"[red]{e}")
        raise typer.Exit(1)
    if preset.source:
        console.print(f"[dim]预设: {preset.source}")
    return preset


@app.command()
def main(
    ctx: typer.Context,
    search_tag: Annotated[Optional[str], typer.Option(
        "--search", "-s", metavar="TAG", rich_help_panel=ACTION,
        help="搜索 tag（支持中文、日文别名），列出帖子数和预估大小")] = None,
    download_tag: Annotated[Optional[str], typer.Option(
        "--download", "-d", metavar="TAG", rich_help_panel=ACTION,
        help="下载带这个 tag 的图片到 datasets/<tag>，更多 tag 直接跟在后面")] = None,
    review_dataset: Annotated[Optional[str], typer.Option(
        "--review", metavar="DATASET", rich_help_panel=ACTION,
        help="在浏览器里整理数据集：去重、丢图、改 tag")] = None,
    preprocess_dataset: Annotated[Optional[str], typer.Option(
        "--preprocess", "-p", metavar="DATASET", rich_help_panel=ACTION,
        help="预览 caption；加 --output 生成训练视图")] = None,
    train_dataset: Annotated[Optional[str], typer.Option(
        "--train", "-t", metavar="DATASET", rich_help_panel=ACTION,
        help="训练 LoRA，结果在 output/<名字>/")] = None,
    resume_run: Annotated[Optional[str], typer.Option(
        "--resume", "-r", metavar="RUN", rich_help_panel=ACTION,
        help="继续中断的训练，RUN 是 output/ 下的目录名")] = None,
    pack_dataset: Annotated[Optional[str], typer.Option(
        "--pack", metavar="DATASET", rich_help_panel=ACTION,
        help="把数据集打包成 datasets/<名字>.tar.zst")] = None,
    unpack_archive: Annotated[Optional[str], typer.Option(
        "--unpack", metavar="ARCHIVE", rich_help_panel=ACTION,
        help="解压 --pack 生成的压缩包（数据集名或压缩包路径）")] = None,
    upload_flag: Annotated[bool, typer.Option(
        "--upload", rich_help_panel=ACTION,
        help="上传训练输出或数据集到自己的 Hugging Face 仓库，名字跟在后面，不写则上传全部训练输出")] = False,
    fetch_name: Annotated[Optional[str], typer.Option(
        "--fetch", metavar="RUN|DATASET", rich_help_panel=ACTION,
        help="从自己的 Hugging Face 仓库取回训练输出或数据集")] = None,
    # 跟在后面的参数：-d / -s 的更多 tag，或者 --upload 要上传的名字
    extra: Annotated[Optional[list[str]], typer.Argument(hidden=True, metavar="TAG")] = None,
    yes: Annotated[bool, typer.Option(
        "--yes", "-y", rich_help_panel=COMMON, help="跳过确认")] = False,
    preset_name: Annotated[Optional[str], typer.Option(
        "--config", "-c", metavar="PRESET", rich_help_panel=COMMON,
        help="预设名（presets/ 下的 YAML）或 YAML 文件路径，默认 default")] = None,
    limit: Annotated[Optional[int], typer.Option(
        min=1, metavar="N", rich_help_panel=COMMON,
        help="-d 最多下载的张数；-s 显示的条数（默认 10）；-p 预览的条数（默认 5）")] = None,
    output: Annotated[Optional[Path], typer.Option(
        file_okay=False, metavar="DIR", rich_help_panel=COMMON,
        help="-d 的保存目录（默认 datasets/<tag>）；-p 时把训练视图生成到这里")] = None,
    port: Annotated[int, typer.Option(
        min=1, max=65535, metavar="N", rich_help_panel=COMMON, help="--review 页面的端口，被占用时自动顺延")] = DEFAULT_PORT,
    include: Annotated[Optional[str], typer.Option(
        metavar="TAGS", rich_help_panel=DOWNLOAD, help="只下载同时带有这些 tag 的帖子，逗号分隔")] = None,
    exclude: Annotated[Optional[str], typer.Option(
        metavar="TAGS", rich_help_panel=DOWNLOAD, help="跳过带有这些 tag 的帖子，逗号分隔")] = None,
    use_mirror: Annotated[Optional[bool], typer.Option(
        "--mirror/--no-mirror", rich_help_panel=DOWNLOAD,
        help="强制启用 / 禁用 Hugging Face 镜像（默认计划下载 200 张以上时启用）")] = None,
    workers: Annotated[Optional[int], typer.Option(
        min=1, metavar="N", rich_help_panel=DOWNLOAD, help="Danbooru CDN 并发数，覆盖 config 的 DOWNLOAD_WORKERS")] = None,
    trigger: Annotated[Optional[str], typer.Option(
        metavar="TEXT", rich_help_panel=PREPROCESS, help="触发词，放在 caption 最前面")] = None,
    remove_tags: Annotated[Optional[str], typer.Option(
        metavar="TAGS", rich_help_panel=PREPROCESS, help="从 caption 中去掉的 tag，逗号分隔")] = None,
    exclude_images: Annotated[Optional[str], typer.Option(
        metavar="TAGS", rich_help_panel=PREPROCESS,
        help="带有这些 tag 的图片不参与训练，逗号分隔（覆盖预设里的列表）")] = None,
    dedup: Annotated[Optional[bool], typer.Option(
        "--dedup/--no-dedup", rich_help_panel=PREPROCESS, help="开启 / 关闭去重")] = None,
    name: Annotated[Optional[str], typer.Option(
        metavar="名字", rich_help_panel=TRAIN, help="输出目录名，默认 <数据集>_<时间>")] = None,
    rank: Annotated[Optional[int], typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="LoRA rank")] = None,
    learning_rate: Annotated[Optional[float], typer.Option(
        "--lr", min=0, metavar="X", rich_help_panel=TRAIN, help="学习率")] = None,
    epochs: Annotated[Optional[int], typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="训练轮数")] = None,
    batch_size: Annotated[Optional[int], typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="batch 大小")] = None,
    resolution: Annotated[Optional[int], typer.Option(
        min=256, metavar="N", rich_help_panel=TRAIN, help="训练分辨率")] = None,
    save_every: Annotated[Optional[int], typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="每 N 个 epoch 保存一次 LoRA 和训练状态")] = None,
    gradient_checkpointing: Annotated[Optional[bool], typer.Option(
        "--gradient-checkpointing/--no-gradient-checkpointing", rich_help_panel=TRAIN,
        help="梯度检查点（省显存）")] = None,
    auto_upload: Annotated[Optional[bool], typer.Option(
        "--auto-upload/--no-auto-upload", rich_help_panel=TRAIN,
        help="每次保存后自动上传训练输出（-r 也可用）")] = None,
) -> None:
    """从 Danbooru 下载图片、整理 caption、训练 Anima LoRA。

    典型流程：llk -s 初音未来 → llk -d hatsune_miku → llk --review hatsune_miku → llk -t hatsune_miku。
    没有在命令行指定的训练和预处理选项取自预设，完整说明见 README。
    """
    actions = {"--search": search_tag, "--download": download_tag, "--review": review_dataset,
               "--preprocess": preprocess_dataset, "--train": train_dataset, "--resume": resume_run,
               "--pack": pack_dataset, "--unpack": unpack_archive, "--upload": upload_flag, "--fetch": fetch_name}
    chosen = [flag for flag, value in actions.items() if value]
    if len(chosen) > 1:
        raise click.UsageError(f"{' 和 '.join(chosen)} 不能同时使用")
    if not chosen:
        if extra:
            flags = list(actions)
            raise click.UsageError(f"需要 {'、'.join(flags[:-1])} 或 {flags[-1]}")
        typer.echo(ctx.get_help())
        raise typer.Exit()

    if search_tag or download_tag:
        config = Config.load()
        if config.has_partial_danbooru_auth:
            console.print("[yellow]Danbooru 认证需要同时填写 DANBOORU_LOGIN (用户名) 和 DANBOORU_API_KEY，当前以匿名身份访问")
        query = " ".join([search_tag or download_tag or "", *(extra or [])])
        if search_tag:
            raise typer.Exit(run_async(search(query, limit or DEFAULT_SEARCH_LIMIT, config)))
        filters = {"include": tag_list(include) or frozenset(), "exclude": tag_list(exclude) or frozenset()}
        raise typer.Exit(run_async(download(query, output, limit, workers, yes, use_mirror, config, **filters)))

    if review_dataset:
        preset = read_preset(preset_name)  # 只用到 dedup_threshold
        raise typer.Exit(review(review_dataset, port, preset.select.dedup_threshold, Config.load()))

    if preprocess_dataset or train_dataset:
        preset = read_preset(preset_name)
        preset = replace(
            preset,
            select=replace(preset.select, **given(exclude_images=tag_list(exclude_images), dedup=dedup)),
            caption=replace(preset.caption, **given(trigger=trigger.strip() if trigger is not None else None,
                                                    remove_tags=tag_list(remove_tags))),
            train=replace(preset.train, **given(
                rank=rank, learning_rate=learning_rate, epochs=epochs, batch_size=batch_size, resolution=resolution,
                save_every_epochs=save_every, gradient_checkpointing=gradient_checkpointing, auto_upload=auto_upload)),
        )
        if preprocess_dataset:
            raise typer.Exit(preprocess(preprocess_dataset, preset, limit or DEFAULT_PREVIEW_SAMPLES, output,
                                        Config.load()))
        assert train_dataset is not None
        raise typer.Exit(train(train_dataset, preset, name, yes, Config.load()))

    if resume_run:
        if fixed := [f"--{param.name.replace('_', '-')}" for param in ctx.command.params
                     if param.name in RESUME_FIXED and ctx.params.get(param.name) is not None]:
            raise click.UsageError(f"--resume 沿用开始训练时的设置，不能再指定 {', '.join(fixed)}")
        raise typer.Exit(resume(resume_run, yes, Config.load(), auto_upload))

    if pack_dataset:
        raise typer.Exit(pack(pack_dataset, yes, Config.load()))
    if unpack_archive:
        raise typer.Exit(unpack(unpack_archive, yes, Config.load()))
    if upload_flag:
        raise typer.Exit(upload(extra or [], yes, Config.load()))
    assert fetch_name is not None
    raise typer.Exit(fetch(fetch_name, yes, Config.load()))
