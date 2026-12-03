import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Self, TypedDict

import numpy as np

from ..core.errors import LoralakeError
from ..core.files import write_text_atomically
from ..core.jsonio import parse_json
from ..core.net import Progress, RemoteFile
from .fingerprint import file_signature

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

type Confidences = dict[str, float]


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
        saved: PredictionsJson = {"version": PREDICTION_VERSION, "images": self.of_image,
                                  "current_names": self.current_name_of}
        write_text_atomically(dataset_dir / PREDICTION_FILE,
                              json.dumps(saved, ensure_ascii=False, separators=(",", ":")))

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
        raise TaggerError("补标需要 PyTorch 和 safetensors", hint="训练环境里已经带有，在那个环境里运行即可") from e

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
                             for index in kept.tolist()}}
            predicted += len(batch)
            on_progress(predicted, len(new))
    except tagger_model.OutOfMemoryError as e:
        raise TaggerError("显存不够，补标没有做完", hint="等显卡空出来后重新运行，已经补过的图片不会重算") from e
    finally:
        if predicted:
            predictions.save(dataset_dir)
