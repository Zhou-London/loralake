import json
import threading
from collections.abc import Iterator
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import ProxyHandler, Request, build_opener

import numpy as np
import pytest
from PIL import Image

from loralake.core.dataset import METADATA_FILE, available_records
from loralake.preprocess.curation import Curation
from loralake.preprocess.dedup import deduplicate
from loralake.preprocess.review import ReviewServer, ReviewSession, bind_to_first_free_port

ANY_FREE_PORT = 0
WEBP_MAGIC = b"RIFF"
directly = build_opener(ProxyHandler({}))


def _noise_image(path: Path, seed: int) -> None:
    pixels = np.random.default_rng(seed).integers(0, 256, (96, 64, 3), dtype=np.uint8)
    Image.fromarray(pixels).save(path, "WEBP", lossless=True)


@pytest.fixture
def server(tmp_path: Path) -> Iterator[ReviewServer]:
    dataset_dir = tmp_path / "miku"
    dataset_dir.mkdir()
    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        for post_id, seed in ((1, 1), (2, 2), (3, 1)):
            _noise_image(dataset_dir / f"danbooru_{post_id}.webp", seed)
            metadata.write(json.dumps({"site": "danbooru", "id": post_id, "file": f"danbooru_{post_id}.webp",
                                       "width": 64, "height": 96, "tags": {"general": ["1girl"]},
                                       "parent_id": 1 if post_id == 2 else None}) + "\n")
    records = available_records(dataset_dir)
    curation = Curation.load(dataset_dir)
    dedup = deduplicate(dataset_dir, records, curation.confirmed_pairs, curation.dropped_keys)
    session = ReviewSession(dataset_dir, records, dedup, curation, tmp_path / "thumbnails")
    review_server = bind_to_first_free_port(ANY_FREE_PORT, session)
    threading.Thread(target=review_server.serve_forever, daemon=True).start()
    yield review_server
    review_server.shutdown()
    review_server.server_close()


def _get(server: ReviewServer, path: str) -> bytes:
    with directly.open(f"http://127.0.0.1:{server.port}{path}", timeout=5) as response:
        return bytes(response.read())


def _post(server: ReviewServer, path: str, body: object) -> dict[str, object]:
    request = Request(f"http://127.0.0.1:{server.port}{path}", data=json.dumps(body).encode(), method="POST")
    with directly.open(request, timeout=5) as response:
        reply: dict[str, object] = json.loads(response.read())
    return reply


def test_identical_images_are_removed_before_review(server: ReviewServer) -> None:
    assert sorted(server.session.records) == ["danbooru_1", "danbooru_2"]


def test_groups_say_why_they_were_grouped_until_confirmed(server: ReviewServer) -> None:
    page = server.session.page_data()
    assert page["groups"] == [{"keys": ["danbooru_1", "danbooru_2"], "why": ["父子帖"], "confirmed": False}]
    assert len(server.session.unsettled_groups) == 1
    assert _post(server, "/api/confirm", {"group": 0}) == {"ok": True}
    assert server.session.page_data()["groups"][0]["confirmed"]
    assert server.session.unsettled_groups == []


def test_the_page_and_images_are_served(server: ReviewServer) -> None:
    assert '"dataset": "miku"' in _get(server, "/").decode()
    assert _get(server, "/img/danbooru_1").startswith(WEBP_MAGIC)
    assert _get(server, "/thumb/danbooru_1").startswith(WEBP_MAGIC)
    assert (server.session.thumbnail_dir / "danbooru_1.webp").exists()
    with pytest.raises(HTTPError, match="404"):
        _get(server, "/img/danbooru_999")


def test_dropping_and_editing_tags_are_saved_to_the_dataset(server: ReviewServer) -> None:
    session = server.session
    assert _post(server, "/api/drop", {"keys": ["danbooru_2"], "dropped": True}) == {"ok": True}
    assert session.kept_count == 1
    reply = _post(server, "/api/tags", {"tags": {"danbooru_1": {"general": ["1girl", "Blue Hair"]}}})
    assert reply["images"] == {"danbooru_1": {"tags": {"general": ["1girl", "blue_hair"]}, "edited": True}}

    saved = Curation.load(session.dataset_dir)
    assert saved.dropped_keys == {"danbooru_2"}
    assert saved.edited_tags == {"danbooru_1": {"general": ["1girl", "blue_hair"]}}

    _post(server, "/api/drop", {"keys": ["danbooru_2"], "dropped": False})
    _post(server, "/api/tags", {"revert": ["danbooru_1"]})
    assert Curation.load(session.dataset_dir) == Curation()


@pytest.mark.parametrize(("path", "body", "status"), [
    ("/api/drop", {"keys": ["danbooru_999"]}, "400"),
    ("/api/tags", {"tags": {"danbooru_1": {"general": "1girl"}}}, "400"),
    ("/api/confirm", {"group": 5}, "400"),
    ("/api/drop", ["not", "an", "object"], "400"),
    ("/api/unknown", {}, "404"),
])
def test_bad_requests_are_refused(server: ReviewServer, path: str, body: object, status: str) -> None:
    with pytest.raises(HTTPError, match=status):
        _post(server, path, body)
    assert Curation.load(server.session.dataset_dir) == Curation()
