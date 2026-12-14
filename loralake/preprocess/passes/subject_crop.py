import csv
import json
import math
import tempfile
from collections.abc import Collection, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Self, TypedDict

import numpy as np
from PIL import Image

from ...core.dataset import CropBox, Record, TagsByCategory
from ...core.errors import LoralakeError
from ...core.files import replaced_atomically, write_text_atomically
from ...core.images import WEBP_METHOD, open_image, to_rgb_or_rgba
from ...core.jsonio import parse_json
from ...core.net import Progress, RemoteFile, RequestError
from ..fingerprint import file_signature, open_on_white
from ..pipeline import Confidences, DatasetState, ExclusionReason, PassRuntime
from ..tags import QUALITY_CATEGORY, is_count_tag
from .aesthetic import (
    SCORE_DECIMALS,
    WEIGHTS_FILE as AESTHETIC_WEIGHTS_FILE,
    canonical_quality_tags,
    model_dir as aesthetic_model_dir,
    model_files_to_download as aesthetic_files_to_download,
    normalize_quality_tier,
    quality_tier_for,
)
from .onnx_detectors import (
    ANIME_HEAD_DEFAULT_THRESHOLD,
    ANIME_HEAD_MODEL,
    ANIME_PERSON_DEFAULT_THRESHOLD,
    ANIME_PERSON_MODEL,
    DetectionBox,
    anime_head_model_path,
    anime_person_model_path,
    box_iou,
    detect_yolo_boxes,
)
from .onnx_runtime import onnx_session
from .tagger import (
    CONFIDENCE_DECIMALS,
    GENERAL_CATEGORY_IN_TAG_LIST,
    LOWEST_CONFIDENCE_KEPT,
    MIN_CONFIDENCE,
    NEVER_SUGGESTED_TAGS,
    PREDICTION_FILE,
    TAG_LIST_FILE,
    WEIGHTS_FILE as TAGGER_WEIGHTS_FILE,
    TagPredictions,
    model_dir as tagger_model_dir,
    model_files_to_download as tagger_files_to_download,
)

CACHE_FILE = ".crop_cache.json"
CACHE_VERSION = 2
CROP_MASKS_DIR = ".crop_masks"
DEFAULT_MIN_ASPECT = 1.5
DEFAULT_MIN_SIZE = 768
DEFAULT_MAX_CROPS_PER_IMAGE = 2
MIN_HEAD_SIDE_PX = 80
MIN_STANDALONE_PERSON_HEIGHT_FRACTION = 0.55
PERSON_MATCH_MARGIN_FRACTION = 0.15
HEADROOM_RATIO = 0.45
HEAD_TOP_ANCHOR_FRACTION = 0.24
HEAD_HORIZONTAL_WEIGHT = 0.65
MAX_CROP_IOU = 0.45
MIN_CROP_SIDE_RATIO = 0.60
PORTRAIT_TALL_ASPECT = 2.0 / 3.0
PORTRAIT_STANDARD_ASPECT = 3.0 / 4.0
SQUARE_ASPECT = 1.0
TALL_BODY_RATIO = 1.25
WIDE_BODY_RATIO = 1.05
BODY_VERTICAL_PADDING = 1.15
HEAD_TO_CROP_HEIGHT_MULTIPLIER = 4.5
CROP_WEBP_QUALITY = 95
REPLACED_BY_CROPS_DETAIL = "replaced_by_crops"

SINGULAR_COUNT_TAGS = frozenset({"1girl", "1boy", "1other"})


@dataclass(frozen=True)
class PlannedCrop:
    box: CropBox
    person_count: int


class CachedCropItem(TypedDict):
    box: list[int]
    person_count: int
    tags: Confidences
    aesthetic_score: float | None


class CropCacheEntry(TypedDict):
    sig: str
    crops: list[CachedCropItem]


class CropCacheJson(TypedDict):
    version: int
    images: dict[str, CropCacheEntry]


def model_files_to_download(
    cache_dir: Path,
    *,
    include_tagger: bool,
    include_aesthetic: bool,
) -> dict[Path, RemoteFile]:
    required: dict[Path, RemoteFile] = {
        anime_head_model_path(cache_dir): ANIME_HEAD_MODEL,
        anime_person_model_path(cache_dir): ANIME_PERSON_MODEL,
    }
    missing = {path: remote for path, remote in required.items() if not path.exists()}
    if include_tagger:
        missing |= tagger_files_to_download(cache_dir)
    if include_aesthetic:
        missing |= aesthetic_files_to_download(cache_dir)
    return missing


def _head_inside_person(head: DetectionBox, person: DetectionBox) -> bool:
    mx = person.width * PERSON_MATCH_MARGIN_FRACTION
    my = person.height * PERSON_MATCH_MARGIN_FRACTION
    return (
        (person.x1 - mx) <= head.center_x <= (person.x2 + mx)
        and (person.y1 - my) <= head.center_y <= (person.y2 + my)
    )


def _synthetic_body_for_head(head: DetectionBox, width: int, height: int) -> DetectionBox:
    cx = head.center_x
    hw, hh = max(1, head.width), max(1, head.height)
    x1 = max(0, round(cx - 2.2 * hw))
    x2 = min(width, round(cx + 2.2 * hw))
    y1 = max(0, round(head.y1 - 0.35 * hh))
    y2 = min(height, round(head.y1 + 5.5 * hh))
    return DetectionBox(x1, y1, x2, y2, head.score)


def _synthetic_head_for_person(person: DetectionBox) -> DetectionBox:
    head_h = max(1, round(person.height * 0.22))
    head_w = max(1, round(min(person.width * 0.55, head_h * 1.1)))
    cx = person.center_x
    x1 = max(person.x1, round(cx - head_w / 2.0))
    x2 = min(person.x2, round(cx + head_w / 2.0))
    return DetectionBox(x1, person.y1, x2, min(person.y2, person.y1 + head_h), person.score)


def _target_aspect_for(body: DetectionBox) -> float:
    body_h = max(1, body.height)
    body_w = max(1, body.width)
    if body_h >= body_w * TALL_BODY_RATIO:
        return PORTRAIT_TALL_ASPECT
    if body_w >= body_h * WIDE_BODY_RATIO:
        return SQUARE_ASPECT
    return PORTRAIT_STANDARD_ASPECT


def _window_for_subject(
    head: DetectionBox,
    body: DetectionBox,
    *,
    width: int,
    height: int,
    min_size: int,
) -> CropBox | None:
    target_ar = _target_aspect_for(body)
    min_area = min_size * min_size
    min_height_for_area = math.ceil(math.sqrt(min_area / target_ar))
    desired_h = max(
        round(body.height * BODY_VERTICAL_PADDING),
        round(head.height * HEAD_TO_CROP_HEIGHT_MULTIPLIER),
        min_height_for_area,
    )
    crop_h = min(height, desired_h)
    crop_w = min(width, max(1, round(crop_h * target_ar)))
    if crop_w * crop_h < min_area:
        expanded_w = min(width, math.ceil(min_area / max(1, crop_h)))
        if expanded_w * crop_h >= min_area and expanded_w / max(1, crop_h) <= 1.25:
            crop_w = expanded_w

    min_side = round(min_size * MIN_CROP_SIDE_RATIO)
    if crop_w * crop_h < min_area or crop_w < min_side or crop_h < min_side:
        return None

    headroom = round(head.height * HEADROOM_RATIO)
    ideal_y1 = round(head.center_y - crop_h * HEAD_TOP_ANCHOR_FRACTION)
    max_y1_for_head = max(0, head.y1 - headroom)
    y1 = min(ideal_y1, max_y1_for_head)
    y1 = max(0, min(height - crop_h, y1))

    anchor_x = head.center_x * HEAD_HORIZONTAL_WEIGHT + body.center_x * (1.0 - HEAD_HORIZONTAL_WEIGHT)
    x1 = max(0, min(width - crop_w, round(anchor_x - crop_w / 2.0)))
    return (x1, y1, x1 + crop_w, y1 + crop_h)


def _count_heads_in_box(heads: list[DetectionBox], box: CropBox) -> int:
    x1, y1, x2, y2 = box
    count = sum(1 for head in heads if x1 <= head.center_x <= x2 and y1 <= head.center_y <= y2)
    return max(1, count)


def plan_subject_crops(
    width: int,
    height: int,
    persons: list[DetectionBox],
    heads: list[DetectionBox],
    *,
    min_size: int = DEFAULT_MIN_SIZE,
    max_crops: int = DEFAULT_MAX_CROPS_PER_IMAGE,
) -> list[PlannedCrop]:
    if width <= 0 or height <= 0 or max_crops <= 0:
        return []
    valid_heads = [head for head in heads if min(head.width, head.height) >= MIN_HEAD_SIDE_PX]
    candidates: list[tuple[DetectionBox, DetectionBox]] = []
    matched_persons: set[int] = set()

    for head in valid_heads:
        containing = [
            (index, person)
            for index, person in enumerate(persons)
            if _head_inside_person(head, person)
        ]
        if containing:
            person_idx, person = min(containing, key=lambda item: item[1].area)
            matched_persons.add(person_idx)
            candidates.append((head, person))
        else:
            candidates.append((head, _synthetic_body_for_head(head, width, height)))

    for index, person in enumerate(persons):
        if index in matched_persons:
            continue
        if person.height >= height * MIN_STANDALONE_PERSON_HEIGHT_FRACTION:
            candidates.append((_synthetic_head_for_person(person), person))

    candidates.sort(key=lambda pair: pair[0].area * 2 + pair[1].area, reverse=True)
    planned: list[PlannedCrop] = []
    for head, body in candidates:
        if len(planned) >= max_crops:
            break
        window = _window_for_subject(head, body, width=width, height=height, min_size=min_size)
        if window is None:
            continue
        if any(box_iou(window, existing.box) > MAX_CROP_IOU for existing in planned):
            continue
        planned.append(PlannedCrop(box=window, person_count=_count_heads_in_box(valid_heads, window)))
    return planned


def _crop_cache_signature(
    source_path: Path,
    min_size: int,
    max_crops: int,
    parent_crop_box: CropBox | None = None,
) -> str:
    base = f"{file_signature(source_path)}:{min_size}:{max_crops}"
    if parent_crop_box is None:
        return base
    x1, y1, x2, y2 = parent_crop_box
    return f"{base}:{x1},{y1},{x2},{y2}"


_CROP_CACHE_MEM: dict[str, tuple[str, dict[str, CropCacheEntry]]] = {}
_TAGGER_CURRENT_NAMES_MEM: dict[str, tuple[str, dict[str, str | None]]] = {}


def _cached_tag_current_names(dataset_dir: Path) -> Mapping[str, str | None]:
    path = dataset_dir / PREDICTION_FILE
    if not path.is_file():
        return {}
    key = str(path.resolve())
    sig = file_signature(path)
    if (cached := _TAGGER_CURRENT_NAMES_MEM.get(key)) is not None and cached[0] == sig:
        return cached[1]
    names = TagPredictions.load(dataset_dir).current_name_of
    _TAGGER_CURRENT_NAMES_MEM[key] = (sig, names)
    return names


@dataclass
class CropCache:
    of_image: dict[str, CropCacheEntry] = field(default_factory=dict)

    @classmethod
    def load(cls, dataset_dir: Path) -> Self:
        path = dataset_dir / CACHE_FILE
        try:
            key = str(path.resolve())
            sig = file_signature(path)
            if (cached := _CROP_CACHE_MEM.get(key)) is not None and cached[0] == sig:
                return cls(dict(cached[1]))
            saved = parse_json(path.read_text(encoding="utf-8"), CropCacheJson)
            if saved["version"] == CACHE_VERSION:
                _CROP_CACHE_MEM[key] = (sig, saved["images"])
                return cls(dict(saved["images"]))
        except (OSError, ValueError, KeyError, TypeError):
            pass
        return cls()

    def save(self, dataset_dir: Path) -> None:
        path = dataset_dir / CACHE_FILE
        saved: CropCacheJson = {"version": CACHE_VERSION, "images": self.of_image}
        write_text_atomically(
            path,
            json.dumps(saved, ensure_ascii=False, separators=(",", ":")),
        )
        _CROP_CACHE_MEM[str(path.resolve())] = (file_signature(path), dict(self.of_image))

    def of(
        self,
        key: str,
        source_path: Path,
        *,
        min_size: int,
        max_crops: int,
        parent_crop_box: CropBox | None = None,
    ) -> list[CachedCropItem] | None:
        entry = self.of_image.get(key)
        expected = _crop_cache_signature(source_path, min_size, max_crops, parent_crop_box)
        return entry["crops"] if entry and entry["sig"] == expected else None


def _all_general_tag_names(tag_list: Path) -> dict[int, str]:
    with tag_list.open(encoding="utf-8", newline="") as rows:
        return {
            index: row["name"]
            for index, row in enumerate(csv.DictReader(rows))
            if row["category"] == GENERAL_CATEGORY_IN_TAG_LIST
        }


def _compute_crop_entries(
    dataset_dir: Path,
    targets: Collection[tuple[Record, Path]],
    cache_dir: Path,
    *,
    min_size: int,
    max_crops: int,
    include_tagger: bool,
    include_aesthetic: bool,
    on_progress: Progress,
) -> None:
    cache = CropCache.load(dataset_dir)
    pending = [
        (record, src)
        for record, src in targets
        if cache.of(
            record.key, src, min_size=min_size, max_crops=max_crops, parent_crop_box=record.crop_box,
        ) is None
    ]
    if not pending:
        return

    planned_by_key: dict[str, tuple[Path, CropBox | None, str, list[PlannedCrop]]] = {}
    done = 0
    with (
        onnx_session(anime_head_model_path(cache_dir)) as head_session,
        onnx_session(anime_person_model_path(cache_dir)) as person_session,
    ):
        for record, src in pending:
            sig = _crop_cache_signature(src, min_size, max_crops, record.crop_box)
            image = open_on_white(src)
            if record.crop_box is not None:
                image = image.crop(record.crop_box)
            heads = detect_yolo_boxes(head_session, image, conf_threshold=ANIME_HEAD_DEFAULT_THRESHOLD)
            persons = detect_yolo_boxes(person_session, image, conf_threshold=ANIME_PERSON_DEFAULT_THRESHOLD)
            planned = plan_subject_crops(
                image.width, image.height, persons, heads, min_size=min_size, max_crops=max_crops,
            )
            planned_by_key[record.key] = (src, record.crop_box, sig, planned)
            done += 1
            on_progress(done, len(pending))

    flat_refs: list[tuple[str, int, Path]] = []
    tags_by_crop: dict[tuple[str, int], Confidences] = {}
    scores_by_crop: dict[tuple[str, int], float | None] = {}

    with tempfile.TemporaryDirectory(prefix="llk_crops_") as tmp_dir:
        tmp_root = Path(tmp_dir)
        for key, (src, parent_crop_box, _sig, crops) in planned_by_key.items():
            if not crops:
                continue
            image = open_on_white(src)
            if parent_crop_box is not None:
                image = image.crop(parent_crop_box)
            for idx, item in enumerate(crops):
                crop_path = tmp_root / f"{key}_c{idx}.webp"
                cropped = to_rgb_or_rgba(image.crop(item.box), allow_alpha=False)
                cropped.save(crop_path, "WEBP", quality=CROP_WEBP_QUALITY, method=WEBP_METHOD)
                flat_refs.append((key, idx, crop_path))

        crop_paths = [path for _, _, path in flat_refs]
        if crop_paths and include_tagger:
            tag_weights = tagger_model_dir(cache_dir) / TAGGER_WEIGHTS_FILE
            tag_csv = tagger_model_dir(cache_dir) / TAG_LIST_FILE
            if tag_weights.is_file() and tag_csv.is_file():
                try:
                    from . import tagger_model

                    name_of = _all_general_tag_names(tag_csv)
                    general_indices = np.array(sorted(name_of))
                    offset = 0
                    for batch in tagger_model.tag_probabilities(crop_paths, tag_weights):
                        for (key, idx, _), probs in zip(flat_refs[offset:offset + len(batch)], batch):
                            kept_idx = general_indices[probs[general_indices] >= LOWEST_CONFIDENCE_KEPT]
                            tags_by_crop[(key, idx)] = {
                                name_of[i]: round(float(probs[i]), CONFIDENCE_DECIMALS)
                                for i in kept_idx.tolist()
                            }
                        offset += len(batch)
                except (ImportError, LoralakeError):
                    pass

        if crop_paths and include_aesthetic:
            aes_weights = aesthetic_model_dir(cache_dir) / AESTHETIC_WEIGHTS_FILE
            if aes_weights.is_file():
                try:
                    from . import aesthetic_model

                    offset = 0
                    for batch in aesthetic_model.hq_probabilities(crop_paths, aes_weights):
                        for (key, idx, _), score in zip(flat_refs[offset:offset + len(batch)], batch):
                            scores_by_crop[(key, idx)] = round(float(score), SCORE_DECIMALS)
                        offset += len(batch)
                except (ImportError, LoralakeError):
                    pass

    for key, (_src, _parent_crop_box, sig, crops) in planned_by_key.items():
        cache.of_image[key] = {
            "sig": sig,
            "crops": [
                {
                    "box": list(item.box),
                    "person_count": item.person_count,
                    "tags": tags_by_crop.get((key, idx), {}),
                    "aesthetic_score": scores_by_crop.get((key, idx)),
                }
                for idx, item in enumerate(crops)
            ],
        }
    cache.save(dataset_dir)


def _crop_mask_if_active(parent_mask: Path, box: CropBox, parent_size: tuple[int, int], target: Path) -> Path | None:
    src_mtime = parent_mask.stat().st_mtime_ns
    if target.is_file() and target.stat().st_mtime_ns >= src_mtime:
        return target
    pw, ph = parent_size
    x1, y1, x2, y2 = box
    with open_image(parent_mask) as raw_mask:
        mask_l = raw_mask.convert("L")
        mw, mh = mask_l.size
        sx = mw / max(1, pw)
        sy = mh / max(1, ph)
        mx1 = max(0, min(mw - 1, int(math.floor(x1 * sx))))
        my1 = max(0, min(mh - 1, int(math.floor(y1 * sy))))
        mx2 = max(mx1 + 1, min(mw, int(math.ceil(x2 * sx))))
        my2 = max(my1 + 1, min(mh, int(math.ceil(y2 * sy))))
        sub = mask_l.crop((mx1, my1, mx2, my2))
        if int(np.asarray(sub, dtype=np.uint8).min()) >= 255:
            return None
        target.parent.mkdir(parents=True, exist_ok=True)
        with replaced_atomically(target) as partial:
            sub.save(partial, "PNG")
        return target


def _infer_crop_count_tags(
    predicted: Confidences,
    person_count: int,
    parent_general: Collection[str],
) -> list[str]:
    predicted_counts = [
        tag
        for tag in sorted(predicted, key=lambda name: -predicted[name])
        if predicted[tag] >= MIN_CONFIDENCE and (is_count_tag(tag) or tag == "solo")
    ]
    if person_count == 1:
        singular = next((tag for tag in predicted_counts if tag in SINGULAR_COUNT_TAGS), None)
        if singular is None:
            if any(tag in parent_general for tag in ("1boy", "2boys", "multiple_boys")) and "1girl" not in parent_general:
                singular = "1boy"
            else:
                singular = "1girl"
        return [singular, "solo"]
    if predicted_counts:
        return [tag for tag in predicted_counts if tag != "solo"]
    return [f"{person_count}girls", "multiple_girls"]


def _build_crop_tags(
    parent: Record,
    item: CachedCropItem,
    current_name_of: Mapping[str, str | None],
    blocked: frozenset[str],
) -> TagsByCategory:
    predicted = item["tags"]
    parent_general = parent.tags.get("general", [])
    general: list[str] = list(_infer_crop_count_tags(predicted, item["person_count"], parent_general))
    seen = set(general)

    if predicted:
        for raw_name in sorted(predicted, key=lambda tag: -predicted[tag]):
            if predicted[raw_name] < MIN_CONFIDENCE:
                continue
            tag = current_name_of.get(raw_name, raw_name)
            if (
                tag is None
                or tag in seen
                or tag in blocked
                or tag in NEVER_SUGGESTED_TAGS
                or is_count_tag(tag)
                or tag == "solo"
            ):
                continue
            seen.add(tag)
            general.append(tag)
    else:
        for tag in parent_general:
            if tag in seen or tag in blocked or is_count_tag(tag) or tag == "solo":
                continue
            seen.add(tag)
            general.append(tag)

    tags: TagsByCategory = {"general": general}
    parent_chars = [tag for tag in parent.tags.get("character", ()) if tag not in blocked]
    if len(parent_chars) == 1 and item["person_count"] == 1:
        tags["character"] = parent_chars
    if parent_artists := [tag for tag in parent.tags.get("artist", ()) if tag not in blocked]:
        tags["artist"] = parent_artists
    if parent_copyrights := [tag for tag in parent.tags.get("copyright", ()) if tag not in blocked]:
        tags["copyright"] = parent_copyrights
    return tags


def _eligible_wide_targets(state: DatasetState, min_aspect: float, min_size: int) -> list[tuple[Record, Path]]:
    targets: list[tuple[Record, Path]] = []
    min_area = min_size * min_size
    for record in state.crop_parent_records:
        if (
            record.width <= 0
            or record.height <= 0
            or record.width / record.height < min_aspect
            or record.width * record.height < min_area
        ):
            continue
        if (src := state.source_image_path(record)).is_file():
            targets.append((record, src))
    return targets


@dataclass(frozen=True)
class SubjectCropPass:
    min_aspect: float = DEFAULT_MIN_ASPECT
    min_size: int = DEFAULT_MIN_SIZE
    max_per_image: int = DEFAULT_MAX_CROPS_PER_IMAGE
    keep_original: bool = True
    name: str = "subject_crop"

    def _compute_missing(self, state: DatasetState, runtime: PassRuntime) -> None:
        if runtime.cache_dir is None:
            return
        targets = _eligible_wide_targets(state, self.min_aspect, self.min_size)
        if not targets:
            return
        cache = CropCache.load(state.dataset_dir)
        if all(
            cache.of(
                record.key,
                src,
                min_size=self.min_size,
                max_crops=self.max_per_image,
                parent_crop_box=record.crop_box,
            ) is not None
            for record, src in targets
        ):
            return
        include_tagger = state.options.add_missing_tags
        include_aesthetic = bool(state.quality_tiers)
        try:
            if (
                to_download := model_files_to_download(
                    runtime.cache_dir,
                    include_tagger=include_tagger,
                    include_aesthetic=include_aesthetic,
                )
            ) and runtime.ensure_files is not None:
                runtime.ensure_files("subject crop model", to_download)
            _compute_crop_entries(
                state.dataset_dir,
                targets,
                runtime.cache_dir,
                min_size=self.min_size,
                max_crops=self.max_per_image,
                include_tagger=include_tagger,
                include_aesthetic=include_aesthetic,
                on_progress=runtime.progress_callback("subject-crop"),
            )
        except (LoralakeError, RequestError) as e:
            if runtime.on_warning is not None:
                runtime.on_warning(f"subject crop skipped: {e}")

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        if runtime.compute_missing:
            self._compute_missing(state, runtime)

        targets = _eligible_wide_targets(state, self.min_aspect, self.min_size)
        if not targets:
            return state
        cache = CropCache.load(state.dataset_dir)
        current_name_of = _cached_tag_current_names(state.dataset_dir)

        spawned: list[Record] = []
        replaced_parents: set[str] = set()
        quality_scores = dict(state.quality_scores)
        quality_tier_by_key = dict(state.quality_tier_by_key)
        quality_raw_by_key = dict(state.quality_raw_by_key)
        default_tier_by_key = dict(state.default_quality_tier_by_key)
        default_raw_by_key = dict(state.default_quality_raw_by_key)
        mask_paths = dict(state.mask_paths)
        removed_by_key = dict(state.removed_tags_by_key)
        excluded_reasons = dict(state.excluded_reasons)
        crop_masks_dir = state.dataset_dir / CROP_MASKS_DIR

        for parent, src in targets:
            items = cache.of(
                parent.key,
                src,
                min_size=self.min_size,
                max_crops=self.max_per_image,
                parent_crop_box=parent.crop_box,
            )
            if not items:
                continue
            parent_blocked = state.removed_tags_by_key.get(parent.key, frozenset())
            parent_mask = state.mask_paths.get(parent.key)
            ox, oy = (parent.crop_box[0], parent.crop_box[1]) if parent.crop_box is not None else (0, 0)
            created_for_parent = 0

            for idx, item in enumerate(items[:self.max_per_image]):
                if len(item["box"]) != 4:
                    continue
                x1, y1, x2, y2 = (int(v) for v in item["box"])
                if x2 <= x1 or y2 <= y1:
                    continue
                local_box: CropBox = (x1, y1, x2, y2)
                crop_box: CropBox = (ox + x1, oy + y1, ox + x2, oy + y2)
                crop_tags = _build_crop_tags(parent, item, current_name_of, parent_blocked)
                crop_record = Record(
                    site=parent.site,
                    id=parent.id,
                    file=parent.file,
                    rating=parent.rating,
                    created_at=parent.created_at,
                    width=x2 - x1,
                    height=y2 - y1,
                    tags=crop_tags,
                    parent_id=parent.parent_id,
                    parent_is_recorded=parent.parent_is_recorded,
                    crop_index=idx,
                    crop_box=crop_box,
                    parent_key=parent.key,
                )
                crop_key = crop_record.key
                if parent_blocked:
                    removed_by_key[crop_key] = parent_blocked

                score = item["aesthetic_score"]
                if score is None:
                    score = state.quality_scores.get(parent.key)
                parent_tier = state.quality_tier_by_key.get(parent.key)
                if (score is not None or parent_tier is not None) and state.quality_tiers:
                    tier = (
                        quality_tier_for(score, state.quality_thresholds)
                        if score is not None
                        else parent_tier
                    )
                    assert tier is not None
                    if parent_tier is not None:
                        tier = min(tier, parent_tier)
                    raw_quality = normalize_quality_tier(state.quality_tiers[tier - 1])
                    if score is not None:
                        quality_scores[crop_key] = score
                    quality_tier_by_key[crop_key] = tier
                    quality_raw_by_key[crop_key] = raw_quality
                    default_tier_by_key[crop_key] = tier
                    default_raw_by_key[crop_key] = raw_quality
                    if raw_quality:
                        crop_record = replace(
                            crop_record,
                            tags={**crop_record.tags, QUALITY_CATEGORY: canonical_quality_tags(raw_quality)},
                        )

                if parent_mask is not None and parent_mask.is_file():
                    cropped_mask_name = f"{crop_key}__{parent_mask.parent.name}__{parent_mask.stem}.png"
                    cropped_mask = _crop_mask_if_active(
                        parent_mask,
                        local_box,
                        (parent.width, parent.height),
                        crop_masks_dir / cropped_mask_name,
                    )
                    if cropped_mask is not None:
                        mask_paths[crop_key] = cropped_mask

                spawned.append(crop_record)
                created_for_parent += 1

            if created_for_parent > 0 and not self.keep_original:
                replaced_parents.add(parent.key)

        if not spawned:
            return state

        for key in replaced_parents:
            reason = ExclusionReason(source=self.name, detail=REPLACED_BY_CROPS_DETAIL)
            excluded_reasons[key] = excluded_reasons.get(key, frozenset()) | {reason}

        updated_records = (*state.records, *spawned)
        updated_dedup = (
            replace(state.dedup, records=[*state.dedup.records, *spawned])
            if state.dedup is not None
            else None
        )
        return replace(
            state,
            records=updated_records,
            dedup=updated_dedup,
            quality_scores=quality_scores,
            quality_tier_by_key=quality_tier_by_key,
            quality_raw_by_key=quality_raw_by_key,
            default_quality_tier_by_key=default_tier_by_key,
            default_quality_raw_by_key=default_raw_by_key,
            mask_paths=mask_paths,
            removed_tags_by_key=removed_by_key,
            excluded_reasons=excluded_reasons,
        )
