import functools
from collections.abc import Callable
from pathlib import Path
from typing import Annotated

import typer

from .commands.act import act
from .commands.archive import pack, unpack
from .commands.download import DownloadRequest, download, search
from .commands.hub import fetch, upload
from .commands.preprocess import preprocess
from .commands.review import review
from .commands.train import resume, train
from .core.config import Config
from .core.console import console, info, print_error, print_usage_error, warn
from .core.errors import Cancelled, ExitCode, LoralakeError
from .preprocess.review import DEFAULT_PORT
from .preprocess.tags import TagSet, canonical_tags
from .presets import Preset, PresetOverrides, load_preset

DEFAULT_SEARCH_LIMIT = 10
DEFAULT_PREVIEW_COUNT = 5
USAGE_ERROR_EXIT_CODE = 2
PARAMETERS_FIXED_WHEN_RESUMING = frozenset({"preset_name", "name"})

ACTION = "Actions (choose one)"
COMMON = "Common"
DOWNLOAD = "Download & Search (-d / -s)"
PREPROCESS = "Preprocess (-p)"
TRAIN = "Train & Resume (-t / -r)"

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
            info("cancelled")
            exit_code = ExitCode.FAILED
        except LoralakeError as e:
            print_error(e)
            exit_code = ExitCode.FAILED
        except KeyboardInterrupt:
            console.print()
            warn("interrupted")
            exit_code = ExitCode.INTERRUPTED
        raise typer.Exit(exit_code)

    return run_and_exit


def _usage_error(ctx: typer.Context, message: str) -> typer.Exit:
    console.print(ctx.get_usage())
    print_usage_error(message)
    return typer.Exit(USAGE_ERROR_EXIT_CODE)


def _flags_given_but_fixed_when_resuming(ctx: typer.Context) -> list[str]:
    return [parameter.opts[0] for parameter in ctx.command.params
            if parameter.name in PARAMETERS_FIXED_WHEN_RESUMING and ctx.params.get(parameter.name) is not None]


def _tags(comma_separated: str | None) -> TagSet | None:
    return None if comma_separated is None else canonical_tags(comma_separated.split(","))


def _load_preset(name: str | None) -> Preset:
    preset = load_preset(name)
    if preset.source:
        info(f"preset: {preset.source}")
    return preset


@app.command()
@exits_with_the_returned_code
def main(
    ctx: typer.Context,
    search_tag: Annotated[str | None, typer.Option(
        "--search", "-s", metavar="TAG", rich_help_panel=ACTION,
        help="Search tags (including aliases) with post counts and size estimates.")] = None,
    download_tag: Annotated[str | None, typer.Option(
        "--download", "-d", metavar="TAG", rich_help_panel=ACTION,
        help="Download images for TAG to datasets/<tag> (extra tags follow).")] = None,
    review_dataset: Annotated[str | None, typer.Option(
        "--review", metavar="DATASET", rich_help_panel=ACTION,
        help="Open the browser review UI (actions, dedup, tagging, white-bg, buckets).")] = None,
    act_dataset: Annotated[str | None, typer.Option(
        "--act", metavar="DATASET", rich_help_panel=ACTION,
        help="Run or manage curation actions (list / undo / remove / clear / verbs).")] = None,
    preprocess_dataset: Annotated[str | None, typer.Option(
        "--preprocess", "-p", metavar="DATASET", rich_help_panel=ACTION,
        help="Preview compiled captions; pass --output to materialize a training view.")] = None,
    train_dataset: Annotated[str | None, typer.Option(
        "--train", "-t", metavar="DATASET", rich_help_panel=ACTION,
        help="Train a LoRA into output/<name>/.")] = None,
    resume_run: Annotated[str | None, typer.Option(
        "--resume", "-r", metavar="RUN", rich_help_panel=ACTION,
        help="Resume an interrupted run under output/.")] = None,
    pack_dataset: Annotated[str | None, typer.Option(
        "--pack", metavar="DATASET", rich_help_panel=ACTION,
        help="Pack a dataset into datasets/<name>.tar.zst.")] = None,
    unpack_archive: Annotated[str | None, typer.Option(
        "--unpack", metavar="ARCHIVE", rich_help_panel=ACTION,
        help="Unpack a dataset archive by name or path.")] = None,
    upload_flag: Annotated[bool, typer.Option(
        "--upload", rich_help_panel=ACTION,
        help="Upload runs or datasets to Hugging Face (names follow; default: all runs).")] = False,
    fetch_name: Annotated[str | None, typer.Option(
        "--fetch", metavar="RUN|DATASET", rich_help_panel=ACTION,
        help="Fetch a run or dataset from Hugging Face.")] = None,
    tags_or_names_after_the_action: Annotated[list[str] | None, typer.Argument(hidden=True, metavar="TAG")] = None,
    yes: Annotated[bool, typer.Option(
        "--yes", "-y", rich_help_panel=COMMON, help="Skip confirmation prompts.")] = False,
    preset_name: Annotated[str | None, typer.Option(
        "--config", "-c", metavar="PRESET", rich_help_panel=COMMON,
        help="Preset name (under presets/) or YAML path (default: default).")] = None,
    limit: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=COMMON,
        help="Max images (-d), search results (-s, default 10), or previews (-p, default 5).")] = None,
    output: Annotated[Path | None, typer.Option(
        file_okay=False, metavar="DIR", rich_help_panel=COMMON,
        help="Download target dir (-d) or materialized training view dir (-p).")] = None,
    port: Annotated[int, typer.Option(
        min=1, max=65535, metavar="N", rich_help_panel=COMMON,
        help="Port for --review (auto-increments if busy).")] = DEFAULT_PORT,
    include: Annotated[str | None, typer.Option(
        metavar="TAGS", rich_help_panel=DOWNLOAD,
        help="Require all of these comma-separated tags when downloading.")] = None,
    exclude: Annotated[str | None, typer.Option(
        metavar="TAGS", rich_help_panel=DOWNLOAD,
        help="Skip posts with any of these comma-separated tags.")] = None,
    use_mirror: Annotated[bool | None, typer.Option(
        "--mirror/--no-mirror", rich_help_panel=DOWNLOAD,
        help="Force-enable or disable the Hugging Face mirror (auto for >=200 images).")] = None,
    workers: Annotated[int | None, typer.Option(
        min=1, metavar="N", rich_help_panel=DOWNLOAD,
        help="Danbooru CDN concurrency (overrides DOWNLOAD_WORKERS).")] = None,
    trace: Annotated[bool, typer.Option(
        "--trace", rich_help_panel=PREPROCESS,
        help="Print per-pass and ActionPass diffs during -p preview.")] = False,
    name: Annotated[str | None, typer.Option(
        "--name", metavar="NAME", rich_help_panel=TRAIN,
        help="Output directory name for -t (default: <dataset>_<timestamp>).")] = None,
    attention_backend: Annotated[str | None, typer.Option(
        metavar="NAME", rich_help_panel=TRAIN,
        help="Attention backend: flash, cudnn, or fa4 (-t / -r).")] = None,
    auto_upload: Annotated[bool | None, typer.Option(
        "--auto-upload/--no-auto-upload", rich_help_panel=TRAIN,
        help="Auto-upload checkpoints after each save (-t / -r).")] = None,
) -> int:
    """Download Danbooru images, curate captions, and train Anima LoRAs.

    Workflow: llk -s hatsune_miku -> llk -d hatsune_miku -> llk --review hatsune_miku -> llk -t hatsune_miku
    """
    trailing = tags_or_names_after_the_action or []
    actions = {"--search": search_tag, "--download": download_tag, "--review": review_dataset,
               "--act": act_dataset, "--preprocess": preprocess_dataset, "--train": train_dataset,
               "--resume": resume_run, "--pack": pack_dataset, "--unpack": unpack_archive,
               "--upload": upload_flag, "--fetch": fetch_name}
    chosen = [flag for flag, value in actions.items() if value]
    if len(chosen) > 1:
        raise _usage_error(ctx, f"cannot combine {' and '.join(chosen)}")
    if not chosen:
        if trailing:
            *flags, last_flag = actions
            raise _usage_error(ctx, f"expected one of {', '.join(flags)}, or {last_flag}")
        typer.echo(ctx.get_help())
        return ExitCode.OK
    if resume_run and (fixed := _flags_given_but_fixed_when_resuming(ctx)):
        raise _usage_error(ctx, f"--resume inherits original run settings; cannot pass {', '.join(fixed)}")

    config = Config.load()
    if tag := search_tag or download_tag:
        if config.has_partial_danbooru_auth:
            warn("partial Danbooru credentials (set both DANBOORU_LOGIN and DANBOORU_API_KEY); continuing anonymously")
        tags = " ".join([tag, *trailing])
        if search_tag:
            return search(tags, limit or DEFAULT_SEARCH_LIMIT, config)
        return download(DownloadRequest(tags, _tags(include) or frozenset(), _tags(exclude) or frozenset(),
                                        output, limit, workers, use_mirror, assume_yes=yes), config)
    if dataset := review_dataset or act_dataset or preprocess_dataset or train_dataset:
        overrides = PresetOverrides(attention_backend=attention_backend, auto_upload=auto_upload)
        preset = overrides.apply_to(_load_preset(preset_name))
        if review_dataset:
            return review(dataset, preset, port, config)
        if act_dataset:
            return act(dataset, trailing, preset, yes, config)
        if preprocess_dataset:
            return preprocess(dataset, preset, limit or DEFAULT_PREVIEW_COUNT, output, config, trace=trace)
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
