import functools
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from .commands.archive import pack, unpack
from .commands.download import DownloadRequest, download, search
from .commands.hub import fetch, upload
from .commands.preprocess import preprocess
from .commands.review import review
from .commands.train import resume, train
from .core.config import Config
from .core.console import console, print_error
from .core.errors import Cancelled, ExitCode, LoralakeError
from .preprocess.review import DEFAULT_PORT
from .preprocess.tags import TagSet, canonical_tags
from .presets import Preset, PresetOverrides, load_preset

DEFAULT_SEARCH_LIMIT = 10
DEFAULT_PREVIEW_COUNT = 5
USAGE_ERROR_EXIT_CODE = 2
PARAMETERS_FIXED_WHEN_RESUMING = frozenset({
    "preset_name", "trigger", "remove_tags", "include_images", "exclude_images", "min_size", "name", "rank", "lr",
    "max_steps", "micro_batch_size_per_gpu", "gradient_accumulation_steps", "resolutions", "max_buckets",
    "min_bucket_size", "save_every_n_steps", "activation_checkpointing", "dedup",
})

ACTION = "操作（一次只能用一个）"
COMMON = "通用选项"
DOWNLOAD = "下载和搜索（-d / -s）"
SELECT = "选图（--review）；没 --review 过的数据集在 -p / -t 时同样适用"
PREPROCESS = "预处理（-p），训练时同样适用"
TRAIN = "训练（-t）"

app = typer.Typer(
    add_completion=False,
    pretty_exceptions_show_locals=False,
    context_settings={"help_option_names": ["-h", "--help"]},
)


def exits_with_the_returned_code[**Parameters](command: Callable[Parameters, int]) -> Callable[Parameters, None]:
    @functools.wraps(command)
    def run_and_exit(*args: Parameters.args, **kwargs: Parameters.kwargs) -> None:
        try:
            exit_code = command(*args, **kwargs)
        except Cancelled:
            console.print("已取消")
            exit_code = ExitCode.FAILED
        except LoralakeError as e:
            print_error(e)
            exit_code = ExitCode.FAILED
        except KeyboardInterrupt:
            console.print("\n[yellow]已中断")
            exit_code = ExitCode.INTERRUPTED
        raise typer.Exit(exit_code)

    return run_and_exit


def _usage_error(ctx: typer.Context, message: str) -> typer.Exit:
    console.print(ctx.get_usage())
    console.print(f"[red]{message}")
    return typer.Exit(USAGE_ERROR_EXIT_CODE)


def _flags_given_but_fixed_when_resuming(ctx: typer.Context) -> list[str]:
    return [parameter.opts[0] for parameter in ctx.command.params
            if parameter.name in PARAMETERS_FIXED_WHEN_RESUMING and ctx.params.get(parameter.name) is not None]


def _tags(comma_separated: str | None) -> TagSet | None:
    return None if comma_separated is None else canonical_tags(comma_separated.split(","))


def _integers(ctx: typer.Context, flag: str, comma_separated: str | None) -> tuple[int, ...] | None:
    if comma_separated is None:
        return None
    try:
        return tuple(int(part) for part in comma_separated.split(","))
    except ValueError:
        raise _usage_error(ctx, f"{flag} 应为逗号分隔的整数（现在是 {comma_separated}）") from None


def _load_preset(name: str | None) -> Preset:
    preset = load_preset(name)
    if preset.source:
        console.print(f"[dim]预设: {preset.source}")
    return preset


@app.command()
@exits_with_the_returned_code
def main(
    ctx: typer.Context,
    search_tag: Annotated[str | None, typer.Option(
        "--search", "-s", metavar="TAG", rich_help_panel=ACTION,
        help="搜索 tag（支持中文、日文别名），列出帖子数和预估大小")] = None,
    download_tag: Annotated[str | None, typer.Option(
        "--download", "-d", metavar="TAG", rich_help_panel=ACTION,
        help="下载带这个 tag 的图片到 datasets/<tag>，更多 tag 直接跟在后面")] = None,
    review_dataset: Annotated[str | None, typer.Option(
        "--review", metavar="DATASET", rich_help_panel=ACTION,
        help="在浏览器里整理数据集：排除、去重、丢图、改 tag、看分桶，留下的就是训练用的图片")] = None,
    preprocess_dataset: Annotated[str | None, typer.Option(
        "--preprocess", "-p", metavar="DATASET", rich_help_panel=ACTION,
        help="预览 caption；加 --output 生成训练视图")] = None,
    train_dataset: Annotated[str | None, typer.Option(
        "--train", "-t", metavar="DATASET", rich_help_panel=ACTION,
        help="训练 LoRA，结果在 output/<名字>/")] = None,
    resume_run: Annotated[str | None, typer.Option(
        "--resume", "-r", metavar="RUN", rich_help_panel=ACTION,
        help="继续中断的训练，RUN 是 output/ 下的目录名")] = None,
    pack_dataset: Annotated[str | None, typer.Option(
        "--pack", metavar="DATASET", rich_help_panel=ACTION,
        help="把数据集打包成 datasets/<名字>.tar.zst")] = None,
    unpack_archive: Annotated[str | None, typer.Option(
        "--unpack", metavar="ARCHIVE", rich_help_panel=ACTION,
        help="解压 --pack 生成的压缩包（数据集名或压缩包路径）")] = None,
    upload_flag: Annotated[bool, typer.Option(
        "--upload", rich_help_panel=ACTION,
        help="上传训练输出或数据集到自己的 Hugging Face 仓库，名字跟在后面，不写则上传全部训练输出")] = False,
    fetch_name: Annotated[str | None, typer.Option(
        "--fetch", metavar="RUN|DATASET", rich_help_panel=ACTION,
        help="从自己的 Hugging Face 仓库取回训练输出或数据集")] = None,
    tags_or_names_after_the_action: Annotated[list[str] | None, typer.Argument(hidden=True, metavar="TAG")] = None,
    yes: Annotated[bool, typer.Option(
        "--yes", "-y", rich_help_panel=COMMON, help="跳过确认")] = False,
    preset_name: Annotated[str | None, typer.Option(
        "--config", "-c", metavar="PRESET", rich_help_panel=COMMON,
        help="预设名（presets/ 下的 YAML）或 YAML 文件路径，默认 default")] = None,
    limit: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=COMMON,
        help="-d 最多下载的张数；-s 显示的条数（默认 10）；-p 预览的条数（默认 5）")] = None,
    output: Annotated[Path | None, typer.Option(
        file_okay=False, metavar="DIR", rich_help_panel=COMMON,
        help="-d 的保存目录（默认 datasets/<tag>）；-p 时把训练视图生成到这里")] = None,
    port: Annotated[int, typer.Option(
        min=1, max=65535, metavar="N", rich_help_panel=COMMON,
        help="--review 页面的端口，被占用时自动顺延")] = DEFAULT_PORT,
    include: Annotated[str | None, typer.Option(
        metavar="TAGS", rich_help_panel=DOWNLOAD, help="只下载同时带有这些 tag 的帖子，逗号分隔")] = None,
    exclude: Annotated[str | None, typer.Option(
        metavar="TAGS", rich_help_panel=DOWNLOAD, help="跳过带有这些 tag 的帖子，逗号分隔")] = None,
    use_mirror: Annotated[bool | None, typer.Option(
        "--mirror/--no-mirror", rich_help_panel=DOWNLOAD,
        help="强制启用 / 禁用 Hugging Face 镜像（默认计划下载 200 张以上时启用）")] = None,
    workers: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=DOWNLOAD,
        help="Danbooru CDN 并发数，覆盖 config 的 DOWNLOAD_WORKERS")] = None,
    trigger: Annotated[str | None, typer.Option(
        metavar="TEXT", rich_help_panel=PREPROCESS, help="触发词，放在 caption 最前面")] = None,
    remove_tags: Annotated[str | None, typer.Option(
        metavar="TAGS", rich_help_panel=PREPROCESS, help="从 caption 中去掉的 tag，逗号分隔")] = None,
    include_images: Annotated[str | None, typer.Option(
        metavar="TAGS", rich_help_panel=SELECT,
        help="只有同时带有这些 tag 的图片参与训练，逗号分隔，可用 * 通配（覆盖预设和页面上的）")] = None,
    exclude_images: Annotated[str | None, typer.Option(
        metavar="TAGS", rich_help_panel=SELECT,
        help="带有这些 tag 的图片不参与训练，逗号分隔，可用 * 通配（覆盖预设和页面上的）")] = None,
    min_size: Annotated[int | None, typer.Option(
        min=0, metavar="PX", rich_help_panel=SELECT,
        help="图片等效正方形边长下限（width×height >= PX²），0 为不限制")] = None,
    dedup: Annotated[bool | None, typer.Option(
        "--dedup/--no-dedup", rich_help_panel=SELECT, help="开启 / 关闭去重")] = None,
    name: Annotated[str | None, typer.Option(
        metavar="名字", rich_help_panel=TRAIN, help="输出目录名，默认 <数据集>_<时间>")] = None,
    rank: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="LoRA rank")] = None,
    lr: Annotated[float | None, typer.Option(
        min=0, metavar="X", rich_help_panel=TRAIN, help="学习率")] = None,
    max_steps: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="训练的总步数")] = None,
    micro_batch_size_per_gpu: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="单卡微批大小（有效 batch = 微批 × 梯度累积）")] = None,
    gradient_accumulation_steps: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="梯度累积步数（与单卡微批相乘得到有效 batch）")] = None,
    resolutions: Annotated[str | None, typer.Option(
        metavar="N[,N...]", rich_help_panel=TRAIN,
        help="训练分辨率，逗号分隔；写几个，每个 epoch 就把所有图过几遍")] = None,
    max_buckets: Annotated[int | None, typer.Option(
        min=1, max=16, metavar="N", rich_help_panel=TRAIN,
        help="自动分桶的最多桶数（1～16）")] = None,
    min_bucket_size: Annotated[int | None, typer.Option(
        min=0, metavar="N", rich_help_panel=TRAIN,
        help="每个桶最少图片张数，不足的自动并入邻桶（0 为自动）")] = None,
    save_every_n_steps: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=TRAIN, help="每 N 步保存一次 LoRA 和训练状态")] = None,
    activation_checkpointing: Annotated[bool | None, typer.Option(
        "--activation-checkpointing/--no-activation-checkpointing", rich_help_panel=TRAIN,
        help="激活检查点（省显存）")] = None,
    attention_backend: Annotated[str | None, typer.Option(
        metavar="NAME", rich_help_panel=TRAIN,
        help="注意力后端：flash、cudnn 或 fa4（-r 也可用）")] = None,
    auto_upload: Annotated[bool | None, typer.Option(
        "--auto-upload/--no-auto-upload", rich_help_panel=TRAIN,
        help="每次保存后自动上传训练输出（-r 也可用）")] = None,
) -> int:
    """从 Danbooru 下载图片、整理 caption、训练 Anima LoRA。

    典型流程：llk -s 初音未来 → llk -d hatsune_miku → llk --review hatsune_miku → llk -t hatsune_miku。
    没有在命令行指定的选项取自预设；选图的选项在 --review 时定下，-p 和 -t 沿用。完整说明见 README。
    """
    trailing = tags_or_names_after_the_action or []
    actions = {"--search": search_tag, "--download": download_tag, "--review": review_dataset,
               "--preprocess": preprocess_dataset, "--train": train_dataset, "--resume": resume_run,
               "--pack": pack_dataset, "--unpack": unpack_archive, "--upload": upload_flag, "--fetch": fetch_name}
    chosen = [flag for flag, value in actions.items() if value]
    if len(chosen) > 1:
        raise _usage_error(ctx, f"{' 和 '.join(chosen)} 不能同时使用")
    if not chosen:
        if trailing:
            *flags, last_flag = actions
            raise _usage_error(ctx, f"需要 {'、'.join(flags)} 或 {last_flag}")
        typer.echo(ctx.get_help())
        return ExitCode.OK
    if resume_run and (fixed := _flags_given_but_fixed_when_resuming(ctx)):
        raise _usage_error(ctx, f"--resume 沿用开始训练时的设置，不能再指定 {', '.join(fixed)}")

    config = Config.load()
    if tag := search_tag or download_tag:
        if config.has_partial_danbooru_auth:
            console.print("[yellow]Danbooru 认证需要同时填写 DANBOORU_LOGIN (用户名) 和 DANBOORU_API_KEY，"
                          "当前以匿名身份访问")
        tags = " ".join([tag, *trailing])
        if search_tag:
            return search(tags, limit or DEFAULT_SEARCH_LIMIT, config)
        return download(DownloadRequest(tags, _tags(include) or frozenset(), _tags(exclude) or frozenset(),
                                        output, limit, workers, use_mirror, assume_yes=yes), config)
    if dataset := review_dataset or preprocess_dataset or train_dataset:
        overrides = PresetOverrides(
            include_images=_tags(include_images), exclude_images=_tags(exclude_images), min_size=min_size, dedup=dedup,
            trigger=None if trigger is None else trigger.strip(), remove_tags=_tags(remove_tags),
            rank=rank, lr=lr, max_steps=max_steps, micro_batch_size_per_gpu=micro_batch_size_per_gpu,
            gradient_accumulation_steps=gradient_accumulation_steps,
            resolutions=_integers(ctx, "--resolutions", resolutions), max_buckets=max_buckets,
            min_bucket_size=min_bucket_size, save_every_n_steps=save_every_n_steps,
            activation_checkpointing=activation_checkpointing, attention_backend=attention_backend,
            auto_upload=auto_upload)
        preset = overrides.apply_to(_load_preset(preset_name))
        if lr is not None and preset.train.optimizer.estimates_step_size:
            raise _usage_error(ctx, f"预设里的优化器是 {preset.train.optimizer.type}，学习率由它自己估计，--lr 不起作用；"
                                    "要让步子大一些或小一些，改预设里的 optimizer.d_coef")
        if review_dataset:
            return review(dataset, preset, frozenset(overrides.given), port, config)
        if preprocess_dataset:
            return preprocess(dataset, preset, limit or DEFAULT_PREVIEW_COUNT, output, config)
        return train(dataset, preset, name, yes, config)
    if resume_run:
        return resume(resume_run, PresetOverrides(attention_backend=attention_backend, auto_upload=auto_upload),
                      yes, config)
    if pack_dataset:
        return pack(pack_dataset, yes, config)
    if unpack_archive:
        return unpack(unpack_archive, yes, config)
    if fetch_name:
        return fetch(fetch_name, yes, config)
    return upload(trailing, yes, config)
