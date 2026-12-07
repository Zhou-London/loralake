import json
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
from PIL import Image

from loralake.core.dataset import METADATA_FILE, Record, available_records
from loralake.preprocess.aesthetic import (
    MODEL_FILES,
    WEIGHTS_FILE,
    AestheticError,
    AestheticScores,
    images_without_aesthetic_score,
    model_dir,
    model_files_to_download,
    quality_tag_for,
    score_new_images,
)
from loralake.preprocess.anima import (
    AnimaCaptionOptions,
    anima_caption,
    anima_prefix_count,
    materialize_anima_view,
)
from loralake.preprocess.curation import Curation
from loralake.preprocess.fingerprint import file_signature
from loralake.preprocess.views import PREFIXES_FILE


def _record(**tags: list[str]) -> Record:
    return Record("danbooru", 1, "danbooru_1.png", rating="general", created_at="2025-05-01", tags=tags)


def _dataset(tmp_path: Path, post_ids: tuple[int, ...] = (1, 2, 3)) -> Path:
    dataset_dir = tmp_path / "azuuru"
    dataset_dir.mkdir()
    with (dataset_dir / METADATA_FILE).open("w", encoding="utf-8") as metadata:
        for post_id in post_ids:
            pixels = np.random.default_rng(post_id).integers(0, 256, (96, 64, 3), dtype=np.uint8)
            Image.fromarray(pixels).save(dataset_dir / f"danbooru_{post_id}.png")
            metadata.write(json.dumps({
                "site": "danbooru",
                "id": post_id,
                "file": f"danbooru_{post_id}.png",
                "width": 64,
                "height": 96,
                "tags": {"general": ["1girl", "smile", "long_hair"]},
            }) + "\n")
    return dataset_dir


def _scored(dataset_dir: Path, score_of_post: dict[int, float]) -> None:
    scores = AestheticScores.load(dataset_dir)
    for record in available_records(dataset_dir):
        if record.id in score_of_post:
            file = dataset_dir / record.file
            scores.of_image[record.key] = {"sig": file_signature(file), "score": score_of_post[record.id]}
    scores.save(dataset_dir)


@pytest.mark.parametrize(("score", "expected"), [
    (0.95, "very aesthetic"),
    (0.7101, "very aesthetic"),
    (0.71, "aesthetic"),
    (0.4501, "aesthetic"),
    (0.45, "displeasing"),
    (0.2701, "displeasing"),
    (0.27, "very displeasing"),
    (0.05, "very displeasing"),
])
def test_scores_map_to_the_four_aesthetic_shadow_tiers(score: float, expected: str) -> None:
    assert quality_tag_for(score) == expected


def test_custom_quality_words_and_blank_tiers_are_respected() -> None:
    custom = ("q_best, q_clean", "", "q_bad", "q_worst")
    record = _record(general=["1girl", "smile"], character=["elaina"])
    options = AnimaCaptionOptions(include_rating=False, include_year=False, include_artist=False,
                                  include_quality=True, quality_tags=custom)

    assert anima_caption(record, options, quality_score=0.88) == "q_best, q_clean, 1girl, elaina, smile"
    assert anima_prefix_count(record, options, quality_score=0.88) == 4
    assert anima_caption(record, options, quality_score=0.60) == "1girl, elaina, smile"
    assert anima_prefix_count(record, options, quality_score=0.60) == 2


def test_quality_tags_are_only_written_when_enabled_and_scored(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, (1, 2))
    _scored(dataset_dir, {1: 0.85})
    records = available_records(dataset_dir)
    view_dir = tmp_path / "view"
    options = AnimaCaptionOptions(include_rating=False, include_year=False, include_artist=False, include_quality=True)

    materialize_anima_view(dataset_dir, records, view_dir, options)
    assert (view_dir / "danbooru_1.txt").read_text(encoding="utf-8") == "very aesthetic, 1girl, smile, long hair"
    assert (view_dir / "danbooru_2.txt").read_text(encoding="utf-8") == "1girl, smile, long hair"
    prefixes = json.loads((view_dir / PREFIXES_FILE).read_text(encoding="utf-8"))
    assert prefixes["very aesthetic, 1girl, smile, long hair"] == 2
    assert prefixes["1girl, smile, long hair"] == 1


def test_manual_quality_edits_in_review_override_or_clear_model_scores_in_captions(tmp_path: Path) -> None:
    dataset_dir = _dataset(tmp_path, (1, 2, 3))
    _scored(dataset_dir, {1: 0.85, 2: 0.82})
    curation = Curation.load(dataset_dir)
    curation.edit_quality("danbooru_1", 3, default_tier=1, default_quality="very aesthetic")
    curation.edit_quality("danbooru_2", 0, default_tier=1, default_quality="very aesthetic")
    curation.edit_quality("danbooru_3", 1, default_tier=None, default_quality=None)
    curation.save(dataset_dir)

    view_dir = tmp_path / "view"
    options = AnimaCaptionOptions(
        include_rating=False, include_year=False, include_artist=False, include_quality=True,
        quality_tags=("aesthetic, best quality, masterpiece", "aesthetic", "displeasing", "very displeasing"),
    )
    materialize_anima_view(dataset_dir, available_records(dataset_dir), view_dir, options)

    assert (view_dir / "danbooru_1.txt").read_text(encoding="utf-8") == "displeasing, 1girl, smile, long hair"
    assert (view_dir / "danbooru_2.txt").read_text(encoding="utf-8") == "1girl, smile, long hair"
    assert (view_dir / "danbooru_3.txt").read_text(encoding="utf-8") == (
        "aesthetic, best quality, masterpiece, 1girl, smile, long hair"
    )
    prefixes = json.loads((view_dir / PREFIXES_FILE).read_text(encoding="utf-8"))
    assert prefixes["aesthetic, best quality, masterpiece, 1girl, smile, long hair"] == 4


def _scorer_that_sees(scores: npt.NDArray[np.float32], monkeypatch: pytest.MonkeyPatch) -> list[list[Path]]:
    aesthetic_model = pytest.importorskip("loralake.preprocess.aesthetic_model")
    calls: list[list[Path]] = []

    def hq_probabilities(paths: list[Path], weights: Path) -> Iterator[npt.NDArray[np.float32]]:
        calls.append(paths)
        for start in range(0, len(paths), 2):
            if start >= len(scores):
                raise aesthetic_model.OutOfMemoryError
            yield scores[start:start + 2]

    monkeypatch.setattr(aesthetic_model, "hq_probabilities", hq_probabilities)
    return calls


def test_scores_are_cached_per_image_and_invalidated_when_file_changes(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_dir = _dataset(tmp_path, (1, 2, 3))
    calls = _scorer_that_sees(np.array([0.82344, 0.512, 0.19], dtype=np.float32), monkeypatch)
    paths = {record.key: dataset_dir / record.file for record in available_records(dataset_dir)}
    progress: list[tuple[int, int]] = []

    assert images_without_aesthetic_score(dataset_dir, paths) == list(paths)
    score_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: progress.append((done, total)))
    assert progress == [(2, 3), (3, 3)]
    assert images_without_aesthetic_score(dataset_dir, paths) == []

    cached = AestheticScores.load(dataset_dir)
    assert cached.of("danbooru_1", paths["danbooru_1"]) == 0.8234
    assert cached.of("danbooru_2", paths["danbooru_2"]) == 0.512

    score_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: None)
    assert len(calls) == 1

    Image.new("RGB", (65, 96)).save(paths["danbooru_3"])
    assert images_without_aesthetic_score(dataset_dir, paths) == ["danbooru_3"]
    score_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: None)
    assert calls[1] == [paths["danbooru_3"]]


def test_scores_computed_before_oom_are_saved(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_dir = _dataset(tmp_path, (1, 2, 3))
    _scorer_that_sees(np.array([0.9, 0.6], dtype=np.float32), monkeypatch)
    paths = {record.key: dataset_dir / record.file for record in available_records(dataset_dir)}
    with pytest.raises(AestheticError, match="显存"):
        score_new_images(dataset_dir, paths, tmp_path / "cache", lambda done, total: None)
    assert images_without_aesthetic_score(dataset_dir, paths) == ["danbooru_3"]


def test_only_missing_aesthetic_weights_are_downloaded(tmp_path: Path) -> None:
    assert [file.name for file in model_files_to_download(tmp_path)] == list(MODEL_FILES)
    model_dir(tmp_path).mkdir()
    (model_dir(tmp_path) / WEIGHTS_FILE).write_bytes(b"weights")
    assert model_files_to_download(tmp_path) == {}


def test_classifier_parameter_names_and_shapes_match_huggingface_vit(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    aesthetic_model = pytest.importorskip("loralake.preprocess.aesthetic_model")

    with torch.device("meta"):
        model = aesthetic_model.AestheticClassifier()
    shapes = {name: tuple(param.shape) for name, param in model.state_dict().items()}
    assert len(shapes) == 6 + 48 * 16 + 2
    assert shapes["vit.embeddings.cls_token"] == (1, 1, 1536)
    assert shapes["vit.embeddings.position_embeddings"] == (1, 257, 1536)
    assert shapes["vit.embeddings.patch_embeddings.projection.weight"] == (1536, 3, 64, 64)
    assert shapes["vit.encoder.layer.0.attention.attention.query.weight"] == (1536, 1536)
    assert shapes["vit.encoder.layer.47.intermediate.dense.weight"] == (4192, 1536)
    assert shapes["vit.encoder.layer.47.output.dense.weight"] == (1536, 4192)
    assert shapes["vit.layernorm.weight"] == (1536,)
    assert shapes["classifier.weight"] == (2, 1536)

    sample = tmp_path / "rgba.png"
    Image.new("RGBA", (80, 120), (100, 150, 200, 128)).save(sample)
    tensor = aesthetic_model.model_input(sample)
    assert tuple(tensor.shape) == (3, 1024, 1024)
    assert tensor.dtype == torch.float32
