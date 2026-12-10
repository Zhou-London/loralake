from collections.abc import Sequence
from typing import Required, TypedDict

from ...core.net import QueryParams
from .base import IMAGE_EXTENSIONS, Booru, BooruError, Page, Post, Query, Sample, TagInfo

DEFAULT_TAG_LIMIT = 2
FREE_METATAGS = ("id:", "rating:")
CATEGORY_NAMES = {0: "general", 1: "artist", 3: "copyright", 4: "character", 5: "meta"}
RATING_NAMES = {"g": "general", "s": "sensitive", "q": "questionable", "e": "explicit"}
POST_FIELDS = ("id,md5,file_url,file_ext,file_size,image_width,image_height,rating,score,source,created_at,parent_id,"
               "tag_string_artist,tag_string_character,tag_string_copyright,tag_string_general,tag_string_meta")
PARENT_FIELDS = "id,parent_id"
INCLUDING_DELETED_POSTS = "status:any"
IDS_PER_REQUEST = 100
TAG_FIELDS = "name,post_count,category"
TAG_USE_FIELDS = "name,post_count,is_deprecated"
ALIAS_FIELDS = "antecedent_name,consequent_name"
TAGS_PER_REQUEST = 50


class PostJson(TypedDict, total=False):
    id: Required[int]
    md5: str | None
    file_url: str | None
    file_ext: str | None
    file_size: int | None
    image_width: int | None
    image_height: int | None
    rating: str | None
    score: int | None
    source: str | None
    created_at: str | None
    parent_id: int | None
    tag_string_artist: str | None
    tag_string_character: str | None
    tag_string_copyright: str | None
    tag_string_general: str | None
    tag_string_meta: str | None


class TagJson(TypedDict, total=False):
    name: str | None
    category: int | None
    post_count: int | None
    is_deprecated: bool | None


class TagAliasJson(TypedDict):
    antecedent_name: str
    consequent_name: str


class SuggestionJson(TypedDict, total=False):
    type: str
    value: str | None
    category: int | None
    post_count: int | None


class WikiPageJson(TypedDict, total=False):
    title: str


class PostCountsJson(TypedDict, total=False):
    posts: int | None


class CountsJson(TypedDict, total=False):
    counts: PostCountsJson


class ProfileJson(TypedDict, total=False):
    tag_query_limit: int | None


def _counts_against_tag_limit(term: str) -> bool:
    return not term.lstrip("-").startswith(FREE_METATAGS)


def _is_metatag(tag: str) -> bool:
    return ":" in tag


class Danbooru(Booru):
    name = "danbooru"
    rating_names = RATING_NAMES
    base_url = "https://danbooru.donmai.us"
    page_size = 200
    max_estimate_pages = 5

    def _auth_params(self) -> dict[str, str]:
        if self.config.has_danbooru_auth:
            return {"login": self.config.danbooru_login, "api_key": self.config.danbooru_api_key}
        return {}

    async def _get[Shape](self, endpoint: str, params: QueryParams, shape: type[Shape]) -> Shape:
        return await self.get_json(f"{self.base_url}/{endpoint}", {**params, **self._auth_params()}, shape)

    async def count(self, tags: str) -> int:
        data = await self._get("counts/posts.json", {"tags": tags}, CountsJson)
        counts = data.get("counts")
        if not isinstance(counts, dict) or "posts" not in counts:
            raise BooruError(f"{self.name} returned no post count for \"{tags}\" (timeout or invalid query)")
        return int(counts["posts"] or 0)

    async def tag_query_limit(self) -> int:
        if not self.config.has_danbooru_auth:
            return DEFAULT_TAG_LIMIT
        profile = await self._get("profile.json", {}, ProfileJson)
        return int(profile.get("tag_query_limit") or DEFAULT_TAG_LIMIT)

    async def _post_counts(self, tags: frozenset[str]) -> dict[str, int]:
        items = await self._get("tags.json", {"search[name_comma]": ",".join(tags), "only": "name,post_count",
                                              "limit": len(tags)}, list[TagJson])
        return {name: item.get("post_count") or 0 for item in items if (name := item.get("name"))}

    async def plan_query(self, tags: str, include: frozenset[str], exclude: frozenset[str]) -> Query:
        exclude = frozenset(tag.lstrip("-") for tag in exclude)
        terms = [*tags.split(), *sorted(filter(_is_metatag, include)),
                 *sorted(f"-{tag}" for tag in filter(_is_metatag, exclude))]
        include = frozenset(tag for tag in include if not _is_metatag(tag))
        exclude = frozenset(tag for tag in exclude if not _is_metatag(tag))
        free_slots = max(await self.tag_query_limit() - sum(map(_counts_against_tag_limit, terms)), 0)
        post_counts = await self._post_counts(include | exclude) if free_slots and include | exclude else {}
        rarest_includes = sorted(include, key=lambda tag: post_counts.get(tag, 0))
        largest_excludes = sorted(exclude, key=lambda tag: -post_counts.get(tag, 0))
        on_server = [*rarest_includes, *(f"-{tag}" for tag in largest_excludes)][:free_slots]
        return Query(" ".join([*terms, *on_server]), include - set(on_server),
                     exclude - {term.removeprefix("-") for term in on_server if term.startswith("-")})

    async def fetch_page(self, query: Query, before_id: int | None) -> Page:
        params: dict[str, str | int] = {"tags": query.server_tags, "limit": self.page_size, "only": POST_FIELDS}
        if before_id is not None:
            params["page"] = f"b{before_id}"
        items = await self._get("posts.json", params, list[PostJson])
        return Page(
            raw_count=len(items),
            min_id=min((item["id"] for item in items), default=None),
            posts=self._parse_posts(items, query),
        )

    async def random_sample(self, query: Query, pages: int = 2) -> Sample:
        raw_count = 0
        posts: list[Post] = []
        for _ in range(pages):
            items = await self._get("posts.json", {"tags": f"{query.server_tags} order:random",
                                                   "limit": self.page_size, "only": POST_FIELDS}, list[PostJson])
            raw_count += len(items)
            posts += self._parse_posts(items, query)
        return Sample(raw_count, posts)

    async def parents_of(self, post_ids: Sequence[int]) -> dict[int, int | None]:
        parents: dict[int, int | None] = {}
        for start in range(0, len(post_ids), IDS_PER_REQUEST):
            ids = ",".join(map(str, post_ids[start:start + IDS_PER_REQUEST]))
            items = await self._get("posts.json", {"tags": f"id:{ids} {INCLUDING_DELETED_POSTS}",
                                                   "limit": self.page_size, "only": PARENT_FIELDS}, list[PostJson])
            parents.update({item["id"]: item.get("parent_id") for item in items})
        return parents

    async def current_tag_names(self, tags: Sequence[str]) -> dict[str, str | None]:
        current: dict[str, str | None] = {}
        for start in range(0, len(tags), TAGS_PER_REQUEST):
            batch = tags[start:start + TAGS_PER_REQUEST]
            names = ",".join(batch)
            found = await self._get("tags.json", {"search[name_comma]": names, "only": TAG_USE_FIELDS,
                                                  "limit": len(batch)}, list[TagJson])
            aliases = await self._get("tag_aliases.json", {
                "search[antecedent_name_comma]": names, "search[status]": "active", "only": ALIAS_FIELDS,
                "limit": len(batch)}, list[TagAliasJson])
            in_use = {item.get("name") for item in found if item.get("post_count") and not item.get("is_deprecated")}
            renamed_to = {alias["antecedent_name"]: alias["consequent_name"] for alias in aliases}
            current |= {tag: tag if tag in in_use else renamed_to.get(tag) for tag in batch}
        return current

    async def search_tags(self, text: str, limit: int) -> list[TagInfo]:
        found: dict[str, TagInfo] = {}

        def add(name: str | None, category: int | None, post_count: int | None) -> None:
            if name and post_count and name not in found and len(found) < limit:
                found[name] = TagInfo(name, CATEGORY_NAMES.get(category or 0, "general"), post_count)

        def add_tags(items: list[TagJson]) -> None:
            for item in items:
                add(item.get("name"), item.get("category"), item.get("post_count"))

        suggestions = await self._get("autocomplete.json", {"search[query]": text, "search[type]": "tag_query",
                                                            "limit": limit}, list[SuggestionJson])
        for suggestion in suggestions:
            if str(suggestion.get("type", "")).startswith("tag"):
                add(suggestion.get("value"), suggestion.get("category"), suggestion.get("post_count"))

        if len(found) < limit and not text.isascii():
            wiki_pages = await self._get("wiki_pages.json", {"search[other_names_match]": f"*{text}*",
                                                             "only": "title", "limit": limit}, list[WikiPageJson])
            titles = [title for page in wiki_pages if (title := page.get("title")) and title not in found]
            if titles:
                add_tags(await self._get("tags.json", {
                    "search[name_comma]": ",".join(titles), "search[order]": "count",
                    "search[post_count]": ">0", "only": TAG_FIELDS, "limit": limit,
                }, list[TagJson]))

        fallback_searches: list[dict[str, str | int]] = [
            {"search[name_or_alias_matches]": text if "*" in text else f"*{text}*", "search[order]": "count"},
            {"search[fuzzy_name_matches]": text, "search[order]": "similarity"},
        ]
        for search in fallback_searches:
            if len(found) >= limit:
                break
            add_tags(await self._get("tags.json", {**search, "search[post_count]": ">0", "only": TAG_FIELDS,
                                                   "limit": limit}, list[TagJson]))
        return list(found.values())

    def _parse_posts(self, items: list[PostJson], query: Query) -> list[Post]:
        return [post for post in map(self._parse_post, items) if post and query.keeps(post)]

    def _parse_post(self, item: PostJson) -> Post | None:
        file_ext = (item.get("file_ext") or "").lower()
        file_url = item.get("file_url")
        if not file_url or file_ext not in IMAGE_EXTENSIONS:
            return None
        return Post(
            site=self.name,
            id=item["id"],
            md5=item.get("md5") or "",
            file_url=file_url,
            file_ext=file_ext,
            width=item.get("image_width") or 0,
            height=item.get("image_height") or 0,
            rating=RATING_NAMES.get(item.get("rating") or "", ""),
            score=item.get("score") or 0,
            tags={
                "artist": (item.get("tag_string_artist") or "").split(),
                "character": (item.get("tag_string_character") or "").split(),
                "copyright": (item.get("tag_string_copyright") or "").split(),
                "general": (item.get("tag_string_general") or "").split(),
                "meta": (item.get("tag_string_meta") or "").split(),
            },
            file_size=item.get("file_size"),
            source_url=item.get("source") or "",
            created_at=item.get("created_at") or "",
            parent_id=item.get("parent_id"),
        )
