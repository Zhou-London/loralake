import errno
import json
import math
import mimetypes
import threading
from collections.abc import Callable, Mapping
from dataclasses import replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypedDict, TypeGuard
from urllib.parse import unquote

from PIL import Image

from ..core.buckets import BucketPlan, buckets_for_ratios, image_aspect_ratio, plan_buckets
from ..core.dataset import Record, TagsByCategory
from ..core.files import replaced_atomically
from ..core.images import WEBP_METHOD, ImageSize, needs_exif_transpose, to_rgb_or_rgba, with_exif_transposed
from .aesthetic import QualityTags, canonical_quality_tags, normalize_quality_tier, tier_score_ranges
from .curation import BucketOptions, SelectOptions, normalize_tags
from .dedup import DedupResult, Relation, ReviewGroup
from .missing_tags import MissingTags
from .selection import exclusion_reasons, is_excluded, required_tags_missing, with_curated_tags
from .tagger import Confidences
from .tags import canonical_tags

DEFAULT_PORT = 8765
PORT_ATTEMPTS = 10
HOST = "127.0.0.1"
PAGE_DIR = Path(__file__).with_name("review_page")
PAGE_FILE = PAGE_DIR / "index.html"
PAGE_DATA_PLACEHOLDER = "__DATA__"
STATIC_ROUTE = "/static/"
IMAGE_ROUTE = "/img/"
THUMBNAIL_ROUTE = "/thumb/"
THUMBNAIL_SIZE = 512
THUMBNAIL_DECODE_SIZE = THUMBNAIL_SIZE * 2
THUMBNAIL_QUALITY = 82
CACHE_SECONDS = 3600
MAX_UI_BUCKETS = 16
MAX_MIN_BUCKET_SIZE = 100_000
TAGS_THAT_HELP_CHOOSING_BETWEEN_DUPLICATES = (
    "textless_version", "english_text", "japanese_text", "chinese_text", "korean_text", "speech_bubble", "logo",
    "watermark", "sample_watermark", "signature", "artist_name", "copyright_notice", "dated", "cropped",
    "variant_set", "revision", "md5_mismatch", "downscaled", "resized", "jpeg_artifacts",
)
POST_URLS = {"danbooru": "https://danbooru.donmai.us/posts/{id}"}
WHY_GROUPED = {Relation.SAME_PARENT_POST: "父子帖", Relation.SIMILAR_HASH: "画面几乎相同",
               Relation.SIMILAR_FEATURES: "画面相似"}

type JsonObject = dict[str, object]
type RequestBody = Mapping[str, object]


class CopyJson(TypedDict):
    key: str
    id: int
    url: str
    w: int
    h: int
    kb: int


class TagsJson(TypedDict):
    tags: TagsByCategory
    edited: bool
    suggested: Confidences | None
    rejected: list[str]
    # 图上命中 exclude_images 的 tag，和 include_images 里图上没有的；两个都空这张图才符合条件
    excluded: list[str]
    missing: list[str]


class QualityJson(TypedDict):
    quality: list[str]
    qualityTier: int | None
    qualityDefaultTier: int | None
    qualityRaw: str | None
    qualityDefault: str | None
    qualityEdited: bool
    qualityScore: float | None


class QualityChoiceJson(TypedDict):
    tier: int
    range: str
    raw: str
    tags: list[str]


class ImageJson(CopyJson, TagsJson, QualityJson):
    rating: str
    dropped: bool
    duplicate: bool


class AutoDroppedJson(TypedDict):
    kept: str
    copies: list[CopyJson]


class GroupJson(TypedDict):
    keys: list[str]
    why: list[str]
    confirmed: bool


class OptionsJson(TypedDict):
    includeImages: list[str]
    excludeImages: list[str]
    dedup: bool
    addMissingTags: bool


class BucketsJson(TypedDict):
    revision: int
    batch: int
    uses: int
    resolutions: int
    ratios: list[float]
    sizes: list[list[ImageSize]]
    of: dict[str, int]
    dropped: int
    stepsPerEpoch: int
    meanCrop: float
    maxBuckets: int
    minBucketSize: int
    customized: bool


class PageJson(TypedDict):
    dataset: str
    options: OptionsJson
    qualityChoices: list[QualityChoiceJson]
    images: list[ImageJson]
    groups: list[GroupJson]
    autoDropped: list[AutoDroppedJson]
    infoTags: tuple[str, ...]
    buckets: BucketsJson


class BadRequest(ValueError):
    pass


def _make_thumbnail(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with Image.open(source) as raw, replaced_atomically(target) as partial:
        if needs_exif_transpose(raw):
            image = with_exif_transposed(raw)
        else:
            raw.draft("RGB", (THUMBNAIL_DECODE_SIZE, THUMBNAIL_DECODE_SIZE))
            image = raw
        image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
        to_rgb_or_rgba(image).save(partial, "WEBP", quality=THUMBNAIL_QUALITY, method=WEBP_METHOD)


def _is_list_of_strings(value: object) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_positive_numbers(value: object) -> TypeGuard[list[int | float]]:
    return (isinstance(value, list)
            and 1 <= len(value) <= MAX_UI_BUCKETS
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
                    for x in value))


def _is_tags_by_category(value: object) -> TypeGuard[TagsByCategory]:
    return isinstance(value, dict) and all(
        isinstance(category, str) and isinstance(tags, list) and all(isinstance(tag, str) for tag in tags)
        for category, tags in value.items())


class ReviewSession:
    def __init__(self, dataset_dir: Path, records: list[Record], dedup: DedupResult | None,
                 missing_tags: MissingTags, thumbnail_dir: Path, options: SelectOptions, batch_size: int,
                 uses_of_each_image: int, resolutions: tuple[int, ...],
                 default_buckets: BucketOptions = BucketOptions(),
                 quality_tags: QualityTags | None = None) -> None:
        auto_dropped = dedup.auto_dropped if dedup else frozenset()
        self.dataset_dir = dataset_dir
        self.thumbnail_dir = thumbnail_dir
        self.records = {record.key: record for record in records if record.key not in auto_dropped}
        self.auto_dropped = {record.key: record for record in records if record.key in auto_dropped}
        self.kept_instead_of = dedup.kept_instead_of if dedup else {}
        self.groups = dedup.groups if dedup else []
        self.missing_tags = missing_tags
        self.curation = missing_tags.curation
        self.quality_tags = replace(quality_tags, curation=self.curation) if quality_tags is not None else None
        if not self.curation.knows_why_dropped:
            in_a_group = {key for group in self.groups for key in group.keys}
            self.curation.dropped_as_duplicates = self.curation.dropped_keys & in_a_group
            self.curation.knows_why_dropped = True
        self.options = options
        self.batch_size = batch_size
        self.uses_of_each_image = uses_of_each_image
        self.resolutions = resolutions
        self.default_bucket_options = default_buckets
        self.bucket_options = self.curation.bucket_options or default_buckets
        self.aspect_ratios = {key: image_aspect_ratio(dataset_dir / record.file)
                              for key, record in self.records.items()}
        self.lock = threading.Lock()
        self._planned: tuple[frozenset[str], BucketOptions, BucketPlan] | None = None
        self._replies_with_buckets = 0

    def _curated(self, record: Record) -> Record:
        return with_curated_tags(record, self.options, self.missing_tags, self.quality_tags)

    def _is_excluded(self, record: Record) -> bool:
        has_conditions = self.options.include_images or self.options.exclude_images or self.options.min_size > 0
        return bool(has_conditions) and is_excluded(self._curated(record), self.options, self.dataset_dir)

    def _is_kept(self, key: str) -> bool:
        return key not in self.curation.dropped_keys and not self._is_excluded(self.records[key])

    @property
    def kept_keys(self) -> list[str]:
        return [key for key in self.records if self._is_kept(key)]

    @property
    def kept_count(self) -> int:
        return len(self.kept_keys)

    @property
    def excluded_count(self) -> int:
        return sum(map(self._is_excluded, self.records.values()))

    @property
    def unsettled_groups(self) -> list[ReviewGroup]:
        return [group for group in self.groups
                if not self.curation.has_confirmed(group.pairs) and sum(map(self._is_kept, group.keys)) > 1]

    @property
    def buckets(self) -> BucketPlan:
        kept = frozenset(self.kept_keys)
        opts = self.bucket_options
        if self._planned is None or self._planned[0] != kept or self._planned[1] != opts:
            ratios = (self.aspect_ratios[key] for key in kept)
            plan = (buckets_for_ratios(ratios, opts.ar_buckets, self.batch_size,
                                       self.uses_of_each_image, self.resolutions)
                    if opts.ar_buckets else
                    plan_buckets(ratios, self.batch_size, self.uses_of_each_image, self.resolutions,
                                 max_buckets=opts.max_buckets, min_bucket_size=opts.min_bucket_size))
            self._planned = (kept, opts, plan)
        return self._planned[2]

    def _buckets(self) -> BucketsJson:
        plan = self.buckets
        self._replies_with_buckets += 1
        bucket_of = plan.buckets_of(list(self.aspect_ratios.values())) if plan.aspect_ratios else []
        return {
            "revision": self._replies_with_buckets, "batch": plan.batch_size, "uses": plan.uses_of_each_image,
            "resolutions": len(plan.resolutions), "ratios": list(plan.aspect_ratios),
            "sizes": [plan.sizes_of(ratio) for ratio in plan.aspect_ratios],
            "of": dict(zip(self.aspect_ratios, bucket_of)),
            "dropped": plan.dropped, "stepsPerEpoch": plan.steps_per_epoch, "meanCrop": plan.mean_crop,
            "maxBuckets": self.bucket_options.max_buckets,
            "minBucketSize": self.bucket_options.min_bucket_size,
            "customized": self.bucket_options != self.default_bucket_options,
        }

    def _tags(self, record: Record) -> TagsJson:
        curated = self._curated(record)
        return {"tags": normalize_tags(self.curation.with_edited_tags(record).tags),
                "edited": record.key in self.curation.edited_tags,
                "suggested": self.missing_tags.suggested_for(record) if self.options.add_missing_tags else None,
                "rejected": sorted(self.curation.rejected_tags.get(record.key, ())),
                "excluded": sorted(exclusion_reasons(curated, self.options, self.dataset_dir)),
                "missing": sorted(required_tags_missing(curated, self.options))}

    def _options(self) -> OptionsJson:
        return {"includeImages": sorted(self.options.include_images),
                "excludeImages": sorted(self.options.exclude_images), "dedup": self.options.dedup,
                "addMissingTags": self.options.add_missing_tags}

    def _copy(self, record: Record) -> CopyJson:
        return {"key": record.key, "id": record.id, "url": POST_URLS.get(record.site, "").format(id=record.id),
                "w": record.width, "h": record.height,
                "kb": round((self.dataset_dir / record.file).stat().st_size / 1024)}

    def _quality(self, record: Record) -> QualityJson:
        if self.quality_tags is None:
            return {
                "quality": [], "qualityTier": None, "qualityDefaultTier": None,
                "qualityRaw": None, "qualityDefault": None, "qualityEdited": False, "qualityScore": None,
            }
        return {
            "quality": self.quality_tags.tags_for(record),
            "qualityTier": self.quality_tags.tier_for(record),
            "qualityDefaultTier": self.quality_tags.default_tier_for(record),
            "qualityRaw": self.quality_tags.raw_for(record),
            "qualityDefault": self.quality_tags.default_raw_for(record),
            "qualityEdited": self.quality_tags.is_edited(record),
            "qualityScore": self.quality_tags.score_for(record),
        }

    def _quality_choices(self) -> list[QualityChoiceJson]:
        if self.quality_tags is None:
            return []
        ranges = tier_score_ranges(self.quality_tags.thresholds)
        return [
            {
                "tier": tier,
                "range": score_range,
                "raw": (raw := self.quality_tags.raw_of_tier(tier)),
                "tags": canonical_quality_tags(raw),
            }
            for tier, score_range in enumerate(ranges, start=1)
        ]

    def _image(self, record: Record) -> ImageJson:
        return {**self._copy(record), **self._tags(record), **self._quality(record), "rating": record.rating,
                "dropped": record.key in self.curation.dropped_keys,
                "duplicate": record.key in self.curation.dropped_as_duplicates}

    def _auto_dropped(self) -> list[AutoDroppedJson]:
        copies_of: dict[str, list[CopyJson]] = {}
        for key, kept in sorted(self.kept_instead_of.items()):
            copies_of.setdefault(kept, []).append(self._copy(self.auto_dropped[key]))
        return [{"kept": kept, "copies": copies}
                for kept, copies in sorted(copies_of.items(), key=lambda item: -self.records[item[0]].id)]

    def page_data(self) -> PageJson:
        newest_first = sorted(self.records.values(), key=lambda record: -record.id)
        with self.lock:
            return {
                "dataset": self.dataset_dir.name,
                "options": self._options(),
                "qualityChoices": self._quality_choices(),
                "images": [self._image(record) for record in newest_first],
                "groups": [{"keys": group.keys, "confirmed": self.curation.has_confirmed(group.pairs),
                            "why": [reason for relation, reason in WHY_GROUPED.items()
                                    if relation in group.relations]}
                           for group in self.groups],
                "autoDropped": self._auto_dropped(),
                "infoTags": TAGS_THAT_HELP_CHOOSING_BETWEEN_DUPLICATES,
                "buckets": self._buckets(),
            }

    def remember_options(self) -> None:
        with self.lock:
            self.curation.reviewed_with = self.options
            self.curation.save(self.dataset_dir)

    def image_path(self, key: str) -> Path | None:
        record = self.records.get(key) or self.auto_dropped.get(key)
        return self.dataset_dir / record.file if record else None

    def thumbnail_path(self, key: str) -> Path | None:
        source = self.image_path(key)
        if source is None or not source.is_file():
            return None
        target = self.thumbnail_dir / f"{key}.webp"
        if not target.exists() or target.stat().st_mtime_ns < source.stat().st_mtime_ns:
            try:
                _make_thumbnail(source, target)
            except (OSError, ValueError):
                return source
        return target

    def _known_keys(self, value: object) -> list[str]:
        if not isinstance(value, list) or not all(isinstance(key, str) and key in self.records for key in value):
            raise BadRequest("keys")
        return value

    def drop(self, body: RequestBody) -> JsonObject:
        keys, dropped = set(self._known_keys(body.get("keys"))), bool(body.get("dropped"))
        with self.lock:
            if dropped:
                self.curation.drop(keys, as_duplicates=bool(body.get("asDuplicates")))
            else:
                self.curation.restore(keys)
            self.curation.save(self.dataset_dir)
            return {"buckets": self._buckets()}

    def set_tags(self, body: RequestBody) -> JsonObject:
        edits = body.get("tags") or {}
        reverted = self._known_keys(body.get("revert") or [])
        if not isinstance(edits, dict) or not all(map(_is_tags_by_category, edits.values())):
            raise BadRequest("tags")
        edited = self._known_keys(list(edits))
        with self.lock:
            for key in edited:
                self.curation.edit_tags(self.records[key], edits[key])
            for key in reverted:
                self.curation.edited_tags.pop(key, None)
            self.curation.save(self.dataset_dir)
            return {"images": {key: self._tags(self.records[key]) for key in [*edited, *reverted]},
                    "buckets": self._buckets()}

    def reject_suggestions(self, body: RequestBody) -> JsonObject:
        keys, tags = self._known_keys(body.get("keys")), body.get("tags")
        if not _is_list_of_strings(tags):
            raise BadRequest("tags")
        with self.lock:
            for key in keys:
                self.curation.reject_tags(key, tags, bool(body.get("rejected")))
            self.curation.save(self.dataset_dir)
            return {"images": {key: self._tags(self.records[key]) for key in keys}, "buckets": self._buckets()}

    def _resolve_quality_tier(self, body: RequestBody) -> int | None:
        assert self.quality_tags is not None
        if "tier" in body:
            tier = body.get("tier")
            if tier is None:
                return None
            if not isinstance(tier, int) or isinstance(tier, bool) or not 0 <= tier <= self.quality_tags.tier_count:
                raise BadRequest("quality")
            return tier
        if "quality" not in body:
            raise BadRequest("quality")
        quality = body.get("quality")
        if quality is None:
            return None
        if not isinstance(quality, str):
            raise BadRequest("quality")
        cleaned = normalize_quality_tier(quality)
        if not cleaned:
            return 0
        for tier in range(1, self.quality_tags.tier_count + 1):
            if self.quality_tags.raw_of_tier(tier) == cleaned:
                return tier
        raise BadRequest("quality")

    def set_quality(self, body: RequestBody) -> JsonObject:
        if self.quality_tags is None:
            raise BadRequest("quality")
        keys = self._known_keys(body.get("keys"))
        target_tier = self._resolve_quality_tier(body)
        with self.lock:
            for key in keys:
                record = self.records[key]
                self.curation.edit_quality(
                    key, target_tier,
                    default_quality=self.quality_tags.default_raw_for(record),
                    default_tier=self.quality_tags.default_tier_for(record),
                )
            self.curation.save(self.dataset_dir)
            return {
                "images": {key: {**self._tags(self.records[key]), **self._quality(self.records[key])}
                           for key in keys},
                "buckets": self._buckets(),
            }

    def set_conditions(self, body: RequestBody) -> JsonObject:
        include, exclude = body.get("include"), body.get("exclude")
        if not _is_list_of_strings(include) or not _is_list_of_strings(exclude):
            raise BadRequest("conditions")
        with self.lock:
            self.options = replace(self.options, include_images=canonical_tags(include),
                                   exclude_images=canonical_tags(exclude))
            self.curation.reviewed_with = self.options
            self.curation.save(self.dataset_dir)
            return {"options": self._options(), "buckets": self._buckets(),
                    "images": {key: self._tags(record) for key, record in self.records.items()}}

    def confirm(self, body: RequestBody) -> JsonObject:
        index = body.get("group")
        if not isinstance(index, int) or not 0 <= index < len(self.groups):
            raise BadRequest("group")
        with self.lock:
            self.curation.confirmed_pairs |= set(self.groups[index].pairs)
            self.curation.save(self.dataset_dir)
        return {}

    def set_buckets(self, body: RequestBody) -> JsonObject:
        with self.lock:
            if body.get("reset") is True:
                updated = self.default_bucket_options
            elif "ratios" in body:
                raw_ratios = body.get("ratios")
                if not _is_positive_numbers(raw_ratios):
                    raise BadRequest("ratios")
                updated = replace(self.bucket_options, ar_buckets=tuple(float(r) for r in raw_ratios))
            else:
                max_b = body.get("maxBuckets", self.bucket_options.max_buckets)
                min_s = body.get("minBucketSize", self.bucket_options.min_bucket_size)
                if (not isinstance(max_b, int) or isinstance(max_b, bool) or not 1 <= max_b <= MAX_UI_BUCKETS
                        or not isinstance(min_s, int) or isinstance(min_s, bool)
                        or not 0 <= min_s <= MAX_MIN_BUCKET_SIZE):
                    raise BadRequest("buckets")
                updated = BucketOptions(max_buckets=max_b, min_bucket_size=min_s, ar_buckets=())
            self.bucket_options = updated
            self.curation.bucket_options = None if updated == self.default_bucket_options else updated
            self.curation.save(self.dataset_dir)
            return {"buckets": self._buckets()}


class ReviewServer(ThreadingHTTPServer):
    def __init__(self, port: int, session: ReviewSession) -> None:
        super().__init__((HOST, port), ReviewRequestHandler)
        self.session = session
        self.actions: dict[str, Callable[[RequestBody], JsonObject]] = {
            "/api/drop": session.drop, "/api/tags": session.set_tags, "/api/confirm": session.confirm,
            "/api/suggestions": session.reject_suggestions, "/api/conditions": session.set_conditions,
            "/api/buckets": session.set_buckets, "/api/quality": session.set_quality,
        }
        self.static_files = {file.relative_to(PAGE_DIR).as_posix(): file
                             for file in PAGE_DIR.rglob("*") if file.is_file() and file != PAGE_FILE}

    @property
    def port(self) -> int:
        return self.server_port


class ReviewRequestHandler(BaseHTTPRequestHandler):
    server: ReviewServer

    def log_message(self, format: str, *args: object) -> None:
        pass

    def _send(self, status: int, body: bytes, content_type: str, cacheable: bool = False) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", f"max-age={CACHE_SECONDS}" if cacheable else "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, status: int, data: JsonObject) -> None:
        self._send(status, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

    def _send_not_found(self) -> None:
        self._send(HTTPStatus.NOT_FOUND, b"not found", "text/plain")

    def _send_file(self, file: Path | None, cacheable: bool) -> None:
        if file is None or not file.is_file():
            self._send_not_found()
            return
        content_type = mimetypes.guess_type(file.name)[0] or "application/octet-stream"
        is_text = content_type.startswith("text/")
        self._send(HTTPStatus.OK, file.read_bytes(), f"{content_type}; charset=utf-8" if is_text else content_type,
                   cacheable)

    def _send_image(self, file: Path | None) -> None:
        self._send_file(file, cacheable=True)

    def _send_page(self) -> None:
        data = json.dumps(self.server.session.page_data(), ensure_ascii=False).replace("</", "<\\/")
        page = PAGE_FILE.read_text(encoding="utf-8").replace(PAGE_DATA_PLACEHOLDER, data)
        self._send(HTTPStatus.OK, page.encode(), "text/html; charset=utf-8")

    def do_GET(self) -> None:
        session = self.server.session
        path = unquote(self.path.split("?", 1)[0])
        if path == "/":
            self._send_page()
        elif path.startswith(IMAGE_ROUTE):
            self._send_image(session.image_path(path.removeprefix(IMAGE_ROUTE)))
        elif path.startswith(THUMBNAIL_ROUTE):
            self._send_image(session.thumbnail_path(path.removeprefix(THUMBNAIL_ROUTE)))
        elif path.startswith(STATIC_ROUTE):
            self._send_file(self.server.static_files.get(path.removeprefix(STATIC_ROUTE)), cacheable=False)
        else:
            self._send_not_found()

    def do_POST(self) -> None:
        if (action := self.server.actions.get(self.path)) is None:
            self._send_not_found()
            return
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length") or 0)))
            if not isinstance(body, dict):
                raise BadRequest("body")
            result = action(body)
        except (ValueError, TypeError) as e:
            self._send_json(HTTPStatus.BAD_REQUEST, {"ok": False, "error": str(e)})
            return
        except OSError as e:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"ok": False, "error": str(e)})
            return
        self._send_json(HTTPStatus.OK, {"ok": True, **result})


def bind_to_first_free_port(first_port: int, session: ReviewSession) -> ReviewServer:
    last_port = first_port + PORT_ATTEMPTS - 1
    for port in range(first_port, last_port + 1):
        try:
            return ReviewServer(port, session)
        except OSError as e:
            if e.errno != errno.EADDRINUSE:
                raise
    raise OSError(errno.EADDRINUSE, f"端口 {first_port}-{last_port} 都被占用，请用 --port 指定其他端口")
