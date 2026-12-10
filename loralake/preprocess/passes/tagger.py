import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, TypedDict

import numpy as np

from ...core.dataset import Record
from ...core.errors import LoralakeError
from ...core.files import write_text_atomically
from ...core.jsonio import parse_json
from ...core.net import Progress, RemoteFile, RequestError
from ..fingerprint import file_signature
from ..pipeline import Confidences, DatasetState, PassRuntime
from ..tags import TAGGER_CATEGORY, TRANSPARENT_BACKGROUND_TAG, is_count_tag

REPO_AT_A_FIXED_COMMIT = ("https://huggingface.co/Bedovyy/pixai-tagger-v1.0-timm/resolve/"
                          "0d72995a99faa55fa6a3bf873d99133f75bff3f6")
WEIGHTS_FILE = "model.safetensors"
TAG_LIST_FILE = "selected_tags.csv"
MODEL_FILES = {
    WEIGHTS_FILE: RemoteFile(f"{REPO_AT_A_FIXED_COMMIT}/{WEIGHTS_FILE}",
                             sha256="8fc574a4949b9a28fd384453430a34cfc98a0b95f8d7d3474d80b96c076dab63"),
    TAG_LIST_FILE: RemoteFile(f"{REPO_AT_A_FIXED_COMMIT}/{TAG_LIST_FILE}",
                              sha256="839d0e7614a8b2b557aa6c9abe9dc430c177f3b91567243ac8a3cffa8f8714c6"),
}
GENERAL_CATEGORY_IN_TAG_LIST = "0"
PREDICTION_FILE = ".tagger_cache.json"
PREDICTION_VERSION = 1
LOWEST_CONFIDENCE_KEPT = 0.2
CONFIDENCE_DECIMALS = 3
# 在四个数据集 1490 张图上看过：0.5 以上的预测几乎都对，0.4～0.5 之间大约五个里错一个
MIN_CONFIDENCE = 0.5
HAIR_COLOURS = frozenset({
    "aqua_hair", "black_hair", "blonde_hair", "blue_hair", "brown_hair", "green_hair", "grey_hair", "orange_hair",
    "pink_hair", "purple_hair", "red_hair", "white_hair"})
EYE_COLOURS = frozenset({
    "aqua_eyes", "black_eyes", "blue_eyes", "brown_eyes", "green_eyes", "grey_eyes", "orange_eyes", "pink_eyes",
    "purple_eyes", "red_eyes", "white_eyes", "yellow_eyes"})
TAGS_OF_WHICH_ONE_IS_ENOUGH = (HAIR_COLOURS, EYE_COLOURS)
NEVER_SUGGESTED_TAGS = frozenset({TRANSPARENT_BACKGROUND_TAG})

type CurrentNames = Mapping[str, str | None]


class TaggerError(LoralakeError):
    pass


class ImagePrediction(TypedDict):
    sig: str
    tags: Confidences


class PredictionsJson(TypedDict):
    version: int
    images: dict[str, ImagePrediction]
    current_names: dict[str, str | None]


def model_dir(cache_dir: Path) -> Path:
    return cache_dir / "pixai_tagger"


def model_files_to_download(cache_dir: Path) -> dict[Path, RemoteFile]:
    return {file: remote for name, remote in MODEL_FILES.items() if not (file := model_dir(cache_dir) / name).exists()}


def _says_how_many_characters(tag: str) -> bool:
    return is_count_tag(tag) or tag == "solo"


def suggested_tags(record: Record, predicted: Confidences, current_name_of: CurrentNames) -> Confidences:
    present = record.all_tags
    suggested: Confidences = {}
    for predicted_name in sorted(predicted, key=lambda tag: -predicted[tag]):
        tag = current_name_of.get(predicted_name, predicted_name)
        differs_from_what_is_tagged = any(tag in tags and tags & present for tags in TAGS_OF_WHICH_ONE_IS_ENOUGH)
        if (predicted[predicted_name] < MIN_CONFIDENCE or tag is None or tag in present
                or tag in NEVER_SUGGESTED_TAGS
                or _says_how_many_characters(tag) or differs_from_what_is_tagged):
            continue
        present.add(tag)
        suggested[tag] = predicted[predicted_name]
    return suggested


@dataclass
class TagPredictions:
    of_image: dict[str, ImagePrediction] = field(default_factory=dict)
    current_name_of: dict[str, str | None] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        try:
            saved = parse_json((dataset_dir / PREDICTION_FILE).read_text(encoding="utf-8"), PredictionsJson)
            if saved["version"] == PREDICTION_VERSION:
                return cls(saved["images"], saved["current_names"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return cls()

    def save(self, dataset_dir: Path) -> None:
        saved: PredictionsJson = {
            "version": PREDICTION_VERSION,
            "images": self.of_image,
            "current_names": self.current_name_of,
        }
        write_text_atomically(
            dataset_dir / PREDICTION_FILE,
            json.dumps(saved, ensure_ascii=False, separators=(",", ":")),
        )

    def of(self, key: str, image: Path) -> Confidences | None:
        prediction = self.of_image.get(key)
        return prediction["tags"] if prediction and prediction["sig"] == file_signature(image) else None


def images_without_prediction(dataset_dir: Path, paths: Mapping[str, Path]) -> list[str]:
    predictions = TagPredictions.load(dataset_dir)
    return [key for key, path in paths.items() if predictions.of(key, path) is None]


def _general_tags(tag_list: Path) -> dict[int, str]:
    with tag_list.open(encoding="utf-8", newline="") as rows:
        return {index: row["name"] for index, row in enumerate(csv.DictReader(rows))
                if row["category"] == GENERAL_CATEGORY_IN_TAG_LIST}


def predict_new_images(dataset_dir: Path, paths: Mapping[str, Path], cache_dir: Path, on_progress: Progress) -> None:
    predictions = TagPredictions.load(dataset_dir)
    new = [key for key, path in paths.items() if predictions.of(key, path) is None]
    if not new:
        return
    try:
        from . import tagger_model
    except ImportError as e:
        raise TaggerError("auto-tagging requires PyTorch and safetensors",
                          hint="run inside the training environment") from e

    name_of = _general_tags(model_dir(cache_dir) / TAG_LIST_FILE)
    general = np.array(sorted(name_of))
    predicted = 0
    try:
        for batch in tagger_model.tag_probabilities([paths[key] for key in new], model_dir(cache_dir) / WEIGHTS_FILE):
            for key, probabilities in zip(new[predicted:predicted + len(batch)], batch):
                kept = general[probabilities[general] >= LOWEST_CONFIDENCE_KEPT]
                predictions.of_image[key] = {
                    "sig": file_signature(paths[key]),
                    "tags": {name_of[index]: round(float(probabilities[index]), CONFIDENCE_DECIMALS)
                             for index in kept.tolist()},
                }
            predicted += len(batch)
            on_progress(predicted, len(new))
    except tagger_model.OutOfMemoryError as e:
        raise TaggerError("out of VRAM during auto-tagging",
                          hint="re-run once VRAM is free; already tagged images are cached") from e
    finally:
        if predicted:
            predictions.save(dataset_dir)


def predicted_names_not_checked_yet(dataset_dir: Path, records: list[Record]) -> list[str]:
    predictions = TagPredictions.load(dataset_dir)
    used_by_the_dataset = {tag for record in records for tag in record.all_tags}
    confident = {
        tag for record in records
        for tag, confidence in (predictions.of(record.key, dataset_dir / record.file) or {}).items()
        if confidence >= MIN_CONFIDENCE
    }
    return sorted(confident - used_by_the_dataset - predictions.current_name_of.keys())


def record_current_names(dataset_dir: Path, current_name_of: CurrentNames) -> None:
    predictions = TagPredictions.load(dataset_dir)
    predictions.current_name_of |= current_name_of
    predictions.save(dataset_dir)


def _merge_tagger_category(record: Record, added: list[str]) -> Record:
    if not added:
        return record
    existing = list(record.tags.get(TAGGER_CATEGORY, ()))
    merged = list(dict.fromkeys([*existing, *added]))
    return replace(record, tags={**record.tags, TAGGER_CATEGORY: merged})


@dataclass(frozen=True)
class TaggerPass:
    name: str = "tagger"

    def _compute_missing(self, state: DatasetState, runtime: PassRuntime) -> None:
        paths = state.image_paths
        if runtime.cache_dir is not None and images_without_prediction(state.dataset_dir, paths):
            try:
                if (to_download := model_files_to_download(runtime.cache_dir)) and runtime.ensure_files is not None:
                    runtime.ensure_files("tagger model", to_download)
                predict_new_images(state.dataset_dir, paths, runtime.cache_dir, runtime.progress_callback("tagger"))
            except (LoralakeError, RequestError) as e:
                if runtime.on_warning is not None:
                    runtime.on_warning(f"auto-tagging skipped: {e}")
        if runtime.resolve_current_tag_names is not None:
            unchecked = predicted_names_not_checked_yet(state.dataset_dir, list(state.raw_records))
            if unchecked:
                try:
                    record_current_names(state.dataset_dir, runtime.resolve_current_tag_names(unchecked))
                except (LoralakeError, RequestError) as e:
                    if runtime.on_warning is not None:
                        runtime.on_warning(f"tag alias check failed ({e}); keeping model tag names")

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        if runtime.compute_missing:
            self._compute_missing(state, runtime)
        predictions = TagPredictions.load(state.dataset_dir)
        merged_suggestions = {key: dict(tags) for key, tags in state.suggested_tags.items()}
        missing_keys = set(state.missing_tagger_keys)
        updated_records: list[Record] = []

        for raw_record, record in zip(state.raw_records, state.records):
            predicted = predictions.of(record.key, state.dataset_dir / record.file)
            if predicted is None:
                missing_keys.add(record.key)
                updated_records.append(record)
                continue
            from_tagger = suggested_tags(raw_record, predicted, predictions.current_name_of)
            existing = merged_suggestions.get(record.key, {})
            merged_suggestions[record.key] = {**from_tagger, **{tag: conf for tag, conf in existing.items()
                                                                if tag not in from_tagger}}
            updated_records.append(_merge_tagger_category(record, list(from_tagger)))

        return replace(
            state,
            records=tuple(updated_records),
            suggested_tags=merged_suggestions,
            missing_tagger_keys=frozenset(missing_keys),
        )
