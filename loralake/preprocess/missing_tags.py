from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Self

from ..core.dataset import Record
from .curation import Curation
from .tagger import Confidences, TagPredictions
from .tags import TAGGER_CATEGORY, is_count_tag

# 在四个数据集 1490 张图上看过：0.5 以上的预测几乎都对，0.4～0.5 之间大约五个里错一个
MIN_CONFIDENCE = 0.5
HAIR_COLOURS = frozenset({
    "aqua_hair", "black_hair", "blonde_hair", "blue_hair", "brown_hair", "green_hair", "grey_hair", "orange_hair",
    "pink_hair", "purple_hair", "red_hair", "white_hair"})
EYE_COLOURS = frozenset({
    "aqua_eyes", "black_eyes", "blue_eyes", "brown_eyes", "green_eyes", "grey_eyes", "orange_eyes", "pink_eyes",
    "purple_eyes", "red_eyes", "white_eyes", "yellow_eyes"})
# 灰发和白发、棕瞳和黄瞳这类颜色本来就难分，Danbooru 上已经标了一种时，模型另报一种多半是看法不同而不是漏标
TAGS_OF_WHICH_ONE_IS_ENOUGH = (HAIR_COLOURS, EYE_COLOURS)

type CurrentNames = Mapping[str, str | None]


def _says_how_many_characters(tag: str) -> bool:
    return is_count_tag(tag) or tag == "solo"


def suggested_tags(record: Record, predicted: Confidences, current_name_of: CurrentNames) -> Confidences:
    present = record.all_tags
    suggested: Confidences = {}
    for predicted_name in sorted(predicted, key=lambda tag: -predicted[tag]):
        tag = current_name_of.get(predicted_name, predicted_name)
        differs_from_what_is_tagged = any(tag in tags and tags & present for tags in TAGS_OF_WHICH_ONE_IS_ENOUGH)
        if (predicted[predicted_name] < MIN_CONFIDENCE or tag is None or tag in present
                or _says_how_many_characters(tag) or differs_from_what_is_tagged):
            continue
        present.add(tag)
        suggested[tag] = predicted[predicted_name]
    return suggested


@dataclass(frozen=True)
class MissingTags:
    dataset_dir: Path
    predictions: TagPredictions
    curation: Curation

    @classmethod
    def of(cls, dataset_dir: Path, curation: Curation) -> Self:
        return cls(dataset_dir, TagPredictions.load(dataset_dir), curation)

    def _predicted_for(self, record: Record) -> Confidences | None:
        return self.predictions.of(record.key, self.dataset_dir / record.file)

    def has_prediction_for(self, record: Record) -> bool:
        return self._predicted_for(record) is not None

    def suggested_for(self, as_downloaded: Record) -> Confidences | None:
        predicted = self._predicted_for(as_downloaded)
        if predicted is None:
            return None
        edited = self.curation.with_edited_tags(as_downloaded)
        removed_by_hand = as_downloaded.all_tags - edited.all_tags
        return {tag: confidence
                for tag, confidence in suggested_tags(edited, predicted, self.predictions.current_name_of).items()
                if tag not in removed_by_hand}

    def added_to(self, as_downloaded: Record) -> Record:
        edited = self.curation.with_edited_tags(as_downloaded)
        rejected = self.curation.rejected_tags.get(as_downloaded.key, set())
        added = [tag for tag in self.suggested_for(as_downloaded) or {} if tag not in rejected]
        return replace(edited, tags={**edited.tags, TAGGER_CATEGORY: added}) if added else edited


def predicted_names_not_checked_yet(dataset_dir: Path, records: list[Record]) -> list[str]:
    predictions = TagPredictions.load(dataset_dir)
    used_by_the_dataset = {tag for record in records for tag in record.all_tags}
    confident = {tag for record in records
                 for tag, confidence in (predictions.of(record.key, dataset_dir / record.file) or {}).items()
                 if confidence >= MIN_CONFIDENCE}
    return sorted(confident - used_by_the_dataset - predictions.current_name_of.keys())


def record_current_names(dataset_dir: Path, current_name_of: CurrentNames) -> None:
    predictions = TagPredictions.load(dataset_dir)
    predictions.current_name_of |= current_name_of
    predictions.save(dataset_dir)
