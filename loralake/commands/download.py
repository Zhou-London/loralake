import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import httpx
from rich.table import Table
from rich.text import Text

from ..core.config import Config
from ..core.console import confirm_or_cancel, console, print_error
from ..core.dataset import available_records, dataset_name
from ..core.errors import ExitCode
from ..core.files import human_size
from ..core.net import RATE_LIMIT_PAUSE, RequestError, make_client, total_pauses
from ..download.booru import Booru, BooruError, Danbooru, Estimate, Query, TagInfo
from ..download.downloader import CDN_BURST_MAX, CDN_PACED_RATE, Downloader, DownloadPlan, DownloadResult
from ..download.mirror import REPO, Mirror, MirrorError

SEARCH_CONCURRENCY = 4
MIRROR_MIN_IMAGES = 200
MIRROR_SHARE_ASSUMED_WHEN_COVERAGE_IS_UNKNOWN = 0.5
FAILURES_SHOWN = 20
CATEGORY_LABEL_AND_STYLE = {
    "artist": ("作者", "red"),
    "character": ("角色", "green"),
    "copyright": ("作品", "magenta"),
    "general": ("通用", "blue"),
    "meta": ("meta", "yellow"),
}


@dataclass(frozen=True)
class DownloadRequest:
    tags: str
    include: frozenset[str]
    exclude: frozenset[str]
    output: Path | None
    limit: int | None
    cdn_workers: int | None
    use_mirror: bool | None
    assume_yes: bool


class MirrorUse(NamedTuple):
    mirror: Mirror | None
    share_of_images: float


NO_MIRROR = MirrorUse(None, 0.0)


def _run_until_interrupted(command: Coroutine[None, None, ExitCode]) -> ExitCode:
    try:
        return asyncio.run(command)
    except KeyboardInterrupt:
        console.print("\n[yellow]已中断，重新运行同一命令可继续下载")
        return ExitCode.INTERRUPTED


def _estimate_cells(estimate: Estimate) -> list[str]:
    approximately = "" if estimate.exact else "≈"
    return [f"{estimate.post_count:,}", f"{approximately}{estimate.image_count:,}",
            f"{approximately}{human_size(estimate.total_bytes)}"]


def _print_search_results(text: str, tags: list[TagInfo], estimates: dict[str, Estimate | None]) -> None:
    table = Table(title=Text(text, style="bold"))
    table.add_column("#", justify="right", style="dim")
    table.add_column("tag", overflow="fold")
    table.add_column("类别")
    table.add_column("帖子数", justify="right")
    table.add_column("可下载图片", justify="right")
    table.add_column("预估大小", justify="right")
    for rank, tag in enumerate(tags, 1):
        label, style = CATEGORY_LABEL_AND_STYLE.get(tag.category, (tag.category, "white"))
        estimate = estimates.get(tag.name)
        cells = _estimate_cells(estimate) if estimate else [f"{tag.post_count:,}", "-", "-"]
        table.add_row(str(rank), Text(tag.name, style=style), Text(label, style=style), *cells)
    console.print(table)
    console.print("[dim]下载: llk --download <tag>")


async def _estimates_by_tag(booru: Booru, tags: list[TagInfo]) -> dict[str, Estimate | None]:
    semaphore = asyncio.Semaphore(SEARCH_CONCURRENCY)

    async def estimate(tag: str) -> tuple[str, Estimate | None]:
        async with semaphore:
            try:
                return tag, await booru.quick_estimate(tag)
            except (BooruError, RequestError):
                return tag, None

    return dict(await asyncio.gather(*(estimate(tag.name) for tag in tags)))


async def _search(text: str, limit: int, config: Config) -> ExitCode:
    text = "_".join(text.split())
    async with make_client(config) as client:
        booru = Danbooru(client, config)
        with console.status("正在搜索 ..."):
            tags = await booru.search_tags(text, limit)
        if not tags:
            console.print(f"[yellow]没有找到与 {text} 匹配的 tag")
            return ExitCode.FAILED
        with console.status(f"正在估算 {len(tags)} 个 tag 的数据量 ..."):
            estimates = await _estimates_by_tag(booru, tags)
    _print_search_results(text, tags, estimates)
    return ExitCode.OK


def search(text: str, limit: int, config: Config) -> ExitCode:
    return _run_until_interrupted(_search(text, limit, config))


async def _choose_mirror(client: httpx.AsyncClient, booru: Booru, query: Query, estimate: Estimate,
                         planned_images: int, use_mirror: bool | None, config: Config) -> MirrorUse:
    if use_mirror is False:
        return NO_MIRROR
    if not config.hf_token:
        if use_mirror:
            console.print("[red]使用镜像需要在 config 中填写 HF_API_KEY")
        return NO_MIRROR
    if use_mirror is None and planned_images < MIRROR_MIN_IMAGES:
        return NO_MIRROR

    with console.status("正在检查 HF 镜像 (首次使用需下载约 80MB 索引) ..."):
        try:
            mirror = await Mirror.open(client, config.hf_token, config.cache_dir)
        except (MirrorError, RequestError) as e:
            console.print(f"[yellow]{e}，本次只从 Danbooru 下载")
            return NO_MIRROR
        try:
            covered_posts = await booru.count(f"{query.server_tags} id:<={mirror.max_id}")
        except (BooruError, RequestError):
            console.print(f"HF 镜像 ({REPO}) 已启用，镜像中有的图片优先从镜像下载")
            return MirrorUse(mirror, MIRROR_SHARE_ASSUMED_WHEN_COVERAGE_IS_UNKNOWN)

    share = covered_posts / estimate.post_count if estimate.post_count else 0
    if share == 0:
        console.print("[dim]HF 镜像中没有该 tag 的图片，全部从 Danbooru 下载")
        return NO_MIRROR
    console.print(f"HF 镜像 ({REPO}) 约覆盖 {round(estimate.image_count * share):,} 张 ({share:.0%})，"
                  "这部分优先从镜像下载")
    return MirrorUse(mirror, share)


def _print_estimate(tags: str, estimate: Estimate) -> None:
    table = Table(title=Text(tags, style="bold"))
    table.add_column("帖子数", justify="right")
    table.add_column("可下载图片", justify="right")
    table.add_column("预估大小", justify="right")
    table.add_row(*_estimate_cells(estimate))
    console.print(table)


def _print_query(query: Query) -> None:
    console.print(f"服务端搜索: {query.server_tags}")
    local = [f"包含 {', '.join(sorted(query.local_include))}"] if query.local_include else []
    local += [f"排除 {', '.join(sorted(query.local_exclude))}"] if query.local_exclude else []
    if local:
        console.print(f"本地过滤 (超出账号 tag 数量限制的部分): {' · '.join(local)}")


def _print_result(result: DownloadResult) -> None:
    sources = f"，镜像 {result.from_mirror:,} / CDN {result.from_cdn:,}" if result.from_mirror else ""
    console.print(f"[green]完成: 新下载 {result.downloaded:,} 张 ({human_size(result.total_bytes)}{sources})，"
                  f"跳过 {result.skipped:,} 张")
    if pauses := total_pauses():
        console.print(f"[yellow]期间被站点限流 {pauses} 次，每次暂停 {RATE_LIMIT_PAUSE:.0f} 秒")
    if result.failed:
        console.print(f"[red]失败 {len(result.failed)} 张:")
        for post, reason in result.failed[:FAILURES_SHOWN]:
            console.print(f"  {post.key} {post.file_url} - {reason}")
        if len(result.failed) > FAILURES_SHOWN:
            console.print(f"  ... 另有 {len(result.failed) - FAILURES_SHOWN} 张")
        console.print("重新运行同一命令即可重试失败项")


def _count_already_downloaded(booru: Booru, query: Query, out_dir: Path) -> int:
    local_records = available_records(out_dir)
    belongs_to_this_query = booru.local_filter(query)
    already_downloaded = sum(map(belongs_to_this_query, local_records)) if belongs_to_this_query else 0
    console.print(f"保存目录: {out_dir}")
    if already_downloaded:
        console.print(f"本地已有本次查询的 {already_downloaded:,} 张，将跳过")
    elif local_records:
        console.print(f"目录中已有 {len(local_records):,} 张，与本次查询重复的会跳过")
    return already_downloaded


async def _download(request: DownloadRequest, config: Config) -> ExitCode:
    out_dir = request.output or config.dataset_dir / dataset_name(request.tags)
    filters_locally = bool(request.include or request.exclude)
    async with make_client(config) as client:
        booru = Danbooru(client, config)
        with console.status("正在查询 ..."):
            query = (await booru.plan_query(request.tags, request.include, request.exclude)
                     if filters_locally else Query(request.tags))
            estimate, prefetched = await booru.estimate(query)
        if filters_locally:
            _print_query(query)
        _print_estimate(query.server_tags, estimate)
        if estimate.image_count == 0:
            console.print("[yellow]没有可下载的图片")
            return ExitCode.OK

        expected_images = max(estimate.image_count - _count_already_downloaded(booru, query, out_dir), 0)
        if request.limit:
            console.print(f"本次最多下载 {request.limit:,} 张")
        planned_images = min(expected_images, request.limit) if request.limit else expected_images
        mirror, mirror_share = await _choose_mirror(client, booru, query, estimate, planned_images,
                                                    request.use_mirror, config)
        cdn_expected = planned_images - round(planned_images * mirror_share)
        if cdn_expected >= CDN_BURST_MAX:
            console.print(f"约 {cdn_expected:,} 张需从 Danbooru CDN 下载，按每秒 {CDN_PACED_RATE} 个请求限速")
        confirm_or_cancel("是否开始下载?", request.assume_yes)

        plan = DownloadPlan(query, prefetched, expected_images, request.limit, mirror_share, cdn_expected)
        downloader = Downloader(client, booru, out_dir, console, plan, request.cdn_workers or config.cdn_workers,
                                mirror, config.mirror_workers)
        listing_failed = False
        try:
            await downloader.run()
        except (BooruError, RequestError) as e:
            print_error(e)
            listing_failed = True

    _print_result(downloader.result)
    if listing_failed:
        return ExitCode.FAILED
    return ExitCode.PARTLY_FAILED if downloader.result.failed else ExitCode.OK


def download(request: DownloadRequest, config: Config) -> ExitCode:
    return _run_until_interrupted(_download(request, config))
