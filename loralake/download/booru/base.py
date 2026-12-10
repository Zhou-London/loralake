from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import httpx

from ...core.config import Config
from ...core.dataset import DownloadSource, Record, RecordJson, TagsByCategory, flatten_tags, record_key
from ...core.errors import LoralakeError
from ...core.jsonio import parse_json
from ...core.net import QueryParams, request

IMAGE_EXTENSIONS = frozenset({"jpg", "jpeg", "png", "webp"})
CAPTION_CATEGORY_ORDER = ("artist", "character", "copyright", "general", "meta")
NON_FILTERING_METATAGS = ("order:", "limit:")
RATING_METATAG = "rating:"
GROUPING_TERMS = frozenset({"", "(", ")", "or"})
ERROR_EXCERPT_LENGTH = 200

type RecordFilter = Callable[[Record], bool]


class BooruError(LoralakeError):
    pass


@dataclass(frozen=True)
class Post:
    site: str
    id: int
    md5: str
    file_url: str
    file_ext: str
    width: int
    height: int
    rating: str
    score: int
    tags: TagsByCategory = field(default_factory=dict)
    file_size: int | None = None
    source_url: str = ""
    created_at: str = ""
    parent_id: int | None = None

    @property
    def key(self) -> str:
        return record_key(self.site, self.id)

    @property
    def filename(self) -> str:
        return f"{self.key}.{self.file_ext}"

    def caption(self) -> str:
        return ", ".join(tag for category in CAPTION_CATEGORY_ORDER for tag in self.tags.get(category, []))

    def to_record(self, saved_file: str, saved_size: tuple[int, int], via: DownloadSource) -> RecordJson:
        return {
            "site": self.site, "id": self.id, "md5": self.md5, "file_url": self.file_url, "file_ext": self.file_ext,
            "width": saved_size[0], "height": saved_size[1], "rating": self.rating, "score": self.score,
            "tags": self.tags, "file_size": self.file_size, "source_url": self.source_url,
            "created_at": self.created_at, "file": saved_file, "via": via, "parent_id": self.parent_id,
        }


@dataclass(frozen=True)
class Page:
    raw_count: int
    min_id: int | None
    posts: list[Post]


@dataclass(frozen=True)
class Sample:
    raw_count: int
    posts: list[Post]


@dataclass(frozen=True)
class Query:
    server_tags: str
    local_include: frozenset[str] = frozenset()
    local_exclude: frozenset[str] = frozenset()

    def keeps(self, post: Post) -> bool:
        tags = flatten_tags(post.tags)
        return self.local_include <= tags and not self.local_exclude & tags


@dataclass(frozen=True)
class Prefetched:
    pages: tuple[Page, ...] = ()
    holds_every_post: bool = False


@dataclass(frozen=True)
class TagInfo:
    name: str
    category: str
    post_count: int


@dataclass(frozen=True)
class Estimate:
    post_count: int
    image_count: int
    total_bytes: int
    exact: bool


def _average_file_size(posts: list[Post]) -> tuple[list[int], float]:
    sizes = [post.file_size for post in posts if post.file_size]
    return sizes, sum(sizes) / len(sizes) if sizes else 0


def extrapolate(post_count: int, sample: Sample) -> Estimate:
    _, average = _average_file_size(sample.posts)
    post_count = max(post_count, sample.raw_count)
    image_count = round(post_count * len(sample.posts) / sample.raw_count) if sample.raw_count else 0
    return Estimate(post_count, image_count, int(average * image_count), exact=False)


def tally(sample: Sample) -> Estimate:
    sizes, average = _average_file_size(sample.posts)
    total_bytes = int(sum(sizes) + average * (len(sample.posts) - len(sizes)))
    return Estimate(sample.raw_count, len(sample.posts), total_bytes, exact=len(sizes) == len(sample.posts))


def _only_the_server_can_evaluate(term: str) -> bool:
    return ":" in term or "*" in term or term.startswith("~") or term in GROUPING_TERMS


class Booru(ABC):
    name: ClassVar[str]
    rating_names: ClassVar[Mapping[str, str]]
    page_size: ClassVar[int] = 100
    max_estimate_pages: ClassVar[int] = 1

    def __init__(self, client: httpx.AsyncClient, config: Config) -> None:
        self.client = client
        self.config = config

    def _ratings_named_by(self, abbreviations: str) -> set[str] | None:
        names = set()
        for abbreviation in abbreviations.split(","):
            name = self.rating_names.get(abbreviation[:1], "")
            if not abbreviation or not name.startswith(abbreviation):
                return None
            names.add(name)
        return names

    def local_filter(self, query: Query) -> RecordFilter | None:
        include, exclude = set(query.local_include), set(query.local_exclude)
        ratings = set(self.rating_names.values())
        for term in query.server_tags.lower().split():
            negated, term = term.startswith("-"), term.removeprefix("-")
            if term.startswith(NON_FILTERING_METATAGS):
                continue
            if term.startswith(RATING_METATAG):
                if (names := self._ratings_named_by(term.removeprefix(RATING_METATAG))) is None:
                    return None
                ratings = ratings - names if negated else ratings & names
            elif _only_the_server_can_evaluate(term):
                return None
            else:
                (exclude if negated else include).add(term)

        def matches(record: Record) -> bool:
            tags = record.all_tags
            return record.rating in ratings and include <= tags and not exclude & tags

        return matches

    async def get_json[Shape](self, url: str, params: QueryParams, shape: type[Shape]) -> Shape:
        response = await request(self.client, "GET", url, params=params)
        if response.status_code >= httpx.codes.BAD_REQUEST:
            raise BooruError(self.describe_error(response))
        try:
            return parse_json(response.content, shape)
        except ValueError as e:
            raise BooruError(f"{self.name} returned unparseable response: {response.text[:ERROR_EXCERPT_LENGTH]}") from e

    def describe_error(self, response: httpx.Response) -> str:
        excerpt = response.text[:ERROR_EXCERPT_LENGTH]
        try:
            data = parse_json(response.content, dict[str, str])
            message = data.get("message") or data.get("error") or excerpt
        except (ValueError, AttributeError):
            message = excerpt
        return f"{self.name} HTTP {response.status_code}: {message}"

    @abstractmethod
    async def count(self, tags: str) -> int: ...

    @abstractmethod
    async def fetch_page(self, query: Query, before_id: int | None) -> Page: ...

    @abstractmethod
    async def random_sample(self, query: Query, pages: int = 2) -> Sample: ...

    @abstractmethod
    async def search_tags(self, text: str, limit: int) -> list[TagInfo]: ...

    @abstractmethod
    async def parents_of(self, post_ids: Sequence[int]) -> dict[int, int | None]: ...

    @abstractmethod
    async def current_tag_names(self, tags: Sequence[str]) -> dict[str, str | None]: ...

    @abstractmethod
    async def plan_query(self, tags: str, include: frozenset[str], exclude: frozenset[str]) -> Query: ...

    async def parents_not_yet_recorded(self, records: Iterable[Record]) -> dict[str, int | None]:
        unrecorded = [record for record in records if record.site == self.name and not record.parent_is_recorded]
        parent_of = await self.parents_of([record.id for record in unrecorded]) if unrecorded else {}
        return {record.key: parent_of[record.id] for record in unrecorded if record.id in parent_of}

    async def estimate(self, query: Query) -> tuple[Estimate, Prefetched]:
        post_count = await self.count(query.server_tags)
        pages: list[Page] = []
        holds_every_post = False
        fits_in_pages = post_count <= self.page_size * self.max_estimate_pages
        before_id = None
        for _ in range(self.max_estimate_pages if fits_in_pages else 1):
            page = await self.fetch_page(query, before_id)
            if page.raw_count == 0:
                holds_every_post = True
                break
            pages.append(page)
            before_id = page.min_id

        prefetched = Prefetched(tuple(pages), holds_every_post)
        fetched = Sample(sum(page.raw_count for page in pages), [post for page in pages for post in page.posts])
        if holds_every_post:
            return tally(fetched), prefetched
        try:
            sample = await self.random_sample(query)
        except BooruError:
            sample = fetched
        return extrapolate(post_count, sample if sample.raw_count else fetched), prefetched

    async def quick_estimate(self, tags: str) -> Estimate:
        post_count = await self.count(tags)
        if post_count == 0:
            return Estimate(0, 0, 0, exact=True)
        sample = await self.random_sample(Query(tags), pages=1)
        if 0 < sample.raw_count < self.page_size and sample.raw_count >= post_count:
            return tally(sample)
        return extrapolate(post_count, sample)

    async def iter_posts(self, query: Query, prefetched: Prefetched, id_below: int | None = None,
                         id_above: int | None = None) -> AsyncIterator[Post]:
        def in_range(post: Post) -> bool:
            return (id_below is None or post.id < id_below) and (id_above is None or post.id > id_above)

        cursor: int | None = None
        for page in prefetched.pages:
            for post in page.posts:
                if in_range(post):
                    yield post
            cursor = page.min_id
            if id_above is not None and cursor is not None and cursor <= id_above:
                return
        if prefetched.holds_every_post:
            return
        if id_below is not None and (cursor is None or cursor > id_below):
            cursor = id_below
        while True:
            page = await self.fetch_page(query, cursor)
            if page.raw_count == 0 or page.min_id is None:
                return
            for post in page.posts:
                if id_above is not None and post.id <= id_above:
                    return
                yield post
            cursor = page.min_id
