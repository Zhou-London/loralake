from ..core.config import Config
from ..core.console import console
from ..core.dataset import available_records, require_dataset
from ..core.errors import CommandError, ExitCode
from ..preprocess.curation import REVIEW_FILE, Curation
from ..preprocess.dedup import deduplicate
from ..preprocess.review import ReviewSession, bind_to_first_free_port

THUMBNAIL_DIR = ".thumbs"


def review(dataset: str, port: int, dedup_threshold: int, config: Config) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    records = available_records(dataset_dir)
    if not records:
        raise CommandError("没有可用的图片")
    curation = Curation.load(dataset_dir)
    with console.status("正在查重 ..."):
        dedup = deduplicate(dataset_dir, [curation.with_edited_tags(record) for record in records],
                            curation.confirmed_pairs, curation.dropped_keys, dedup_threshold)
    session = ReviewSession(dataset_dir, records, dedup, curation,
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
                  f"疑似重复还有 {len(session.unsettled_groups):,} 组待确认")
    return ExitCode.OK
