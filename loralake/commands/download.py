import asyncio
from collections.abc import Coroutine
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import httpx
from rich.table import Table
from rich.text import Text

from ..core.config import Config
from ..core.console import confirm_or_cancel, console, hint, info, kv_table, ok, print_error, print_usage_error, status, warn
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
    "artist": ("artist", "red"),
    "character": ("character", "green"),
    "copyright": ("copyright", "magenta"),
    "general": ("general", "blue"),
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
        console.print()
        warn("interrupted; rerun the same command to resume")
        return ExitCode.INTERRUPTED


def _estimate_cells(estimate: Estimate) -> list[str]:
    approximately = "" if estimate.exact else "~"
    return [f"{estimate.post_count:,}", f"{approximately}{estimate.image_count:,}",
            f"{approximately}{human_size(estimate.total_bytes)}"]


def _print_search_results(text: str, tags: list[TagInfo], estimates: dict[str, Estimate | None]) -> None:
    table = Table(title=Text(text, style="bold"), title_justify="left", box=None,
                  header_style="dim", padding=(0, 2, 0, 0))
    table.add_column("#", justify="right", style="dim")
    table.add_column("tag", overflow="fold")
    table.add_column("category")
    table.add_column("posts", justify="right")
    table.add_column("images", justify="right")
    table.add_column("size", justify="right")
    for rank, tag in enumerate(tags, 1):
        label, style = CATEGORY_LABEL_AND_STYLE.get(tag.category, (tag.category, "white"))
        estimate = estimates.get(tag.name)
        cells = _estimate_cells(estimate) if estimate else [f"{tag.post_count:,}", "-", "-"]
        table.add_row(str(rank), Text(tag.name, style=style), Text(label, style=style), *cells)
    console.print(table)
    hint("download with: llk -d <tag>")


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
        with status("searching tags..."):
            tags = await booru.search_tags(text, limit)
        if not tags:
            warn(f"no tags matched {text}")
            return ExitCode.FAILED
        with status(f"estimating {len(tags)} tags..."):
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
            print_usage_error("mirror requires HF_API_KEY in config")
        return NO_MIRROR
    if use_mirror is None and planned_images < MIRROR_MIN_IMAGES:
        return NO_MIRROR

    with status("checking HF mirror (first run downloads ~80MB index)..."):
        try:
            mirror = await Mirror.open(client, config.hf_token, config.cache_dir)
        except (MirrorError, RequestError) as e:
            warn(f"{e}; falling back to Danbooru CDN")
            return NO_MIRROR
        try:
            covered_posts = await booru.count(f"{query.server_tags} id:<={mirror.max_id}")
        except (BooruError, RequestError):
            info(f"mirror: {REPO} enabled (coverage unknown)")
            return MirrorUse(mirror, MIRROR_SHARE_ASSUMED_WHEN_COVERAGE_IS_UNKNOWN)

    share = covered_posts / estimate.post_count if estimate.post_count else 0
    if share == 0:
        info("mirror: no matching images; using Danbooru CDN")
        return NO_MIRROR
    info(f"mirror: {REPO} covers ~{round(estimate.image_count * share):,} images ({share:.0%})")
    return MirrorUse(mirror, share)


def _format_local_filter(query: Query) -> str | None:
    parts: list[str] = []
    if query.local_include:
        parts.append(f"include {', '.join(sorted(query.local_include))}")
    if query.local_exclude:
        parts.append(f"exclude {', '.join(sorted(query.local_exclude))}")
    return " · ".join(parts) if parts else None


def _print_result(result: DownloadResult) -> None:
    sources = f", {result.from_mirror:,} mirror / {result.from_cdn:,} cdn" if result.from_mirror else ""
    ok(f"downloaded {result.downloaded:,} images ({human_size(result.total_bytes)}{sources}), skipped {result.skipped:,}")
    if pauses := total_pauses():
        warn(f"rate-limited {pauses} time(s) ({RATE_LIMIT_PAUSE:.0f}s pause each)")
    if result.failed:
        print_usage_error(f"{len(result.failed)} download(s) failed")
        for post, reason in result.failed[:FAILURES_SHOWN]:
            console.print(f"  {post.key} {post.file_url} - {reason}")
        if len(result.failed) > FAILURES_SHOWN:
            info(f"  ... {len(result.failed) - FAILURES_SHOWN} more")
        hint("rerun the same command to retry failed items")


def _describe_local_dir(booru: Booru, query: Query, out_dir: Path) -> tuple[int, str]:
    local_records = available_records(out_dir)
    belongs_to_this_query = booru.local_filter(query)
    already_downloaded = sum(map(belongs_to_this_query, local_records)) if belongs_to_this_query else 0
    if already_downloaded:
        return already_downloaded, f"{out_dir} ({already_downloaded:,} already local, skipping)"
    if local_records:
        return 0, f"{out_dir} ({len(local_records):,} existing, duplicates skipped)"
    return 0, str(out_dir)


async def _download(request: DownloadRequest, config: Config) -> ExitCode:
    out_dir = request.output or config.dataset_dir / dataset_name(request.tags)
    filters_locally = bool(request.include or request.exclude)
    async with make_client(config) as client:
        booru = Danbooru(client, config)
        with status("querying Danbooru..."):
            query = (await booru.plan_query(request.tags, request.include, request.exclude)
                     if filters_locally else Query(request.tags))
            estimate, prefetched = await booru.estimate(query)

        posts, images, size = _estimate_cells(estimate)
        rows: list[tuple[str, str]] = [("query", query.server_tags)]
        if filters_locally and (local_filter := _format_local_filter(query)):
            rows.append(("filter", local_filter))
        rows.append(("estimate", f"{posts} posts · {images} images · {size}"))
        if estimate.image_count == 0:
            kv_table(rows)
            warn("no downloadable images")
            return ExitCode.OK

        already_downloaded, output_desc = _describe_local_dir(booru, query, out_dir)
        rows.append(("output", output_desc))
        if request.limit:
            rows.append(("limit", f"{request.limit:,} images"))
        kv_table(rows)

        expected_images = max(estimate.image_count - already_downloaded, 0)
        planned_images = min(expected_images, request.limit) if request.limit else expected_images
        mirror, mirror_share = await _choose_mirror(client, booru, query, estimate, planned_images,
                                                    request.use_mirror, config)
        cdn_expected = planned_images - round(planned_images * mirror_share)
        if cdn_expected >= CDN_BURST_MAX:
            info(f"cdn: ~{cdn_expected:,} images paced at {CDN_PACED_RATE} req/s")
        confirm_or_cancel("Start download?", request.assume_yes)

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
