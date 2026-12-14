import math
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TypeGuard

from PIL import Image

from ...core.buckets import BucketPlan, buckets_for_ratios, image_aspect_ratio, plan_buckets, record_aspect_ratio
from ...core.dataset import CropBox, Record
from ...core.files import replaced_atomically
from ...core.images import (
    WEBP_METHOD,
    needs_exif_transpose,
    open_image,
    to_rgb_or_rgba,
    with_exif_transposed,
)
from ..passes.action import (
    ActionError,
    ActionVerb,
    action_passes_for,
    append_and_compact,
    format_action,
    migrate_legacy_curation,
    parse_action,
)
from ..passes.dedup import DedupPass, RelatedPairs
from ..passes.white_background import RAW_MASKS_DIR
from ..pipeline import DatasetPass, DatasetState, PassRuntime, ReviewGroup, run_passes
from ..state import BucketOptions, Curation
from .serializers import (
    BucketsJson,
    DeltaJson,
    FinalSampleJson,
    ImageJson,
    OptionsJson,
    PageJson,
    final_preview_version,
    serialize_actions,
    serialize_auto_dropped,
    serialize_buckets,
    serialize_final_preview,
    serialize_groups,
    serialize_image,
    serialize_quality_choices,
    TAGS_THAT_HELP_CHOOSING_BETWEEN_DUPLICATES,
)

THUMBNAIL_SIZE = 512
THUMBNAIL_DECODE_SIZE = THUMBNAIL_SIZE * 2
THUMBNAIL_QUALITY = 82
FINAL_PREVIEW_QUALITY = 92
FINAL_THUMB_DIR = "final"
FINAL_FULL_DIR = "final_full"
MAX_UI_BUCKETS = 16
MAX_MIN_BUCKET_SIZE = 100_000
MAX_UNDO_DEPTH = 100

type JsonObject = dict[str, object]
type RequestBody = Mapping[str, object]


class BadRequest(ValueError):
    pass


def _make_thumbnail(source: Path, target: Path, crop_box: CropBox | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with open_image(source) as raw, replaced_atomically(target) as partial:
        if crop_box is not None:
            image = to_rgb_or_rgba(raw, allow_alpha=True).crop(crop_box)
        elif needs_exif_transpose(raw):
            image = with_exif_transposed(raw)
        else:
            raw.draft("RGB", (THUMBNAIL_DECODE_SIZE, THUMBNAIL_DECODE_SIZE))
            image = raw
        image.thumbnail((THUMBNAIL_SIZE, THUMBNAIL_SIZE), Image.Resampling.LANCZOS)
        to_rgb_or_rgba(image).save(partial, "WEBP", quality=THUMBNAIL_QUALITY, method=WEBP_METHOD)


def _make_cropped_preview(source: Path, target: Path, crop_box: CropBox) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with open_image(source) as raw, replaced_atomically(target) as partial:
        cropped = to_rgb_or_rgba(raw, allow_alpha=True).crop(crop_box)
        cropped.save(partial, "WEBP", quality=FINAL_PREVIEW_QUALITY, method=WEBP_METHOD)


def _is_list_of_strings(value: object) -> TypeGuard[list[str]]:
    return isinstance(value, list) and all(isinstance(item, str) for item in value)


def _is_positive_numbers(value: object) -> TypeGuard[list[int | float]]:
    return (
        isinstance(value, list)
        and 1 <= len(value) <= MAX_UI_BUCKETS
        and all(
            isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x) and x > 0
            for x in value
        )
    )


class ReviewSession:
    def __init__(
        self,
        base_state: DatasetState,
        thumbnail_dir: Path,
        batch_size: int,
        uses_of_each_image: int,
        resolutions: tuple[int, ...],
        *,
        post_dedup_passes: Sequence[DatasetPass] = (),
        compile_passes: Sequence[DatasetPass] = (),
        related_pairs: RelatedPairs | None = None,
        default_buckets: BucketOptions = BucketOptions(),
        runtime: PassRuntime = PassRuntime(),
    ) -> None:
        self.dataset_dir = base_state.dataset_dir
        self.thumbnail_dir = thumbnail_dir
        self.curation: Curation = migrate_legacy_curation(base_state.curation, base_state.raw_records)
        self.base_state = replace(base_state, curation=self.curation)
        self.preset_actions = base_state.options.actions
        self.post_dedup_passes = tuple(post_dedup_passes)
        self.compile_passes = tuple(compile_passes)
        self.related_pairs = related_pairs
        self.runtime = replace(runtime, compute_missing=False)
        self._compute_runtime = replace(runtime, compute_missing=True, on_progress=None)
        self.batch_size = batch_size
        self.uses_of_each_image = uses_of_each_image
        self.resolutions = resolutions
        self.default_bucket_options = default_buckets
        self.bucket_options = self.curation.bucket_options or default_buckets
        self.lock = threading.Lock()
        self.undo_stack: list[list[str]] = []
        self.redo_stack: list[list[str]] = []
        self._planned: tuple[frozenset[str], BucketOptions, BucketPlan] | None = None
        self._final_planned: tuple[tuple[tuple[str, float], ...], BucketOptions, BucketPlan] | None = None
        self._replies_with_buckets = 0

        self._raw_by_key: dict[str, Record] = {record.key: record for record in base_state.raw_records}
        self._kb_by_key: dict[str, int] = {
            record.key: round((self.dataset_dir / record.file).stat().st_size / 1024)
            for record in base_state.raw_records
        }
        self._preset_has_overrides = any(
            parse_action(cmd).verb in (ActionVerb.SET_QUALITY, ActionVerb.SET_WHITE_BG)
            for cmd in self.preset_actions
        )
        self._after_preset_state = run_passes(
            self.base_state,
            action_passes_for(self.preset_actions, source="preset"),
            self.runtime,
        )
        self._after_dedup_state = self._after_preset_state
        self.state, self.final_state = self._recompute()
        self.aspect_ratios: dict[str, float] = {
            record.key: image_aspect_ratio(self.dataset_dir / record.file)
            for record in self.state.active_records
        }

    def _recompute(self) -> tuple[DatasetState, DatasetState]:
        current = replace(self._after_preset_state, curation=self.curation)
        passes: list[DatasetPass] = list(action_passes_for(self.curation.actions, source="review"))
        if self.base_state.options.dedup:
            passes.append(DedupPass(mode=self.base_state.options.dedup, related=self.related_pairs))
        after_dedup = run_passes(current, passes, self.runtime)
        self._after_dedup_state = after_dedup
        state = run_passes(after_dedup, self.compile_passes, self.runtime)
        if not self.post_dedup_passes:
            return state, state
        final_state = run_passes(after_dedup, (*self.post_dedup_passes, *self.compile_passes), self.runtime)
        return state, final_state

    @property
    def active_by_key(self) -> dict[str, Record]:
        return {record.key: record for record in self.state.active_records}

    @property
    def kept_keys(self) -> list[str]:
        return [record.key for record in self.state.kept_records]

    @property
    def kept_count(self) -> int:
        return len(self.state.kept_records)

    @property
    def excluded_count(self) -> int:
        active_keys = {record.key for record in self.state.active_records}
        return len(self.state.excluded_keys & active_keys)

    @property
    def unsettled_groups(self) -> list[ReviewGroup]:
        if self.state.dedup is None:
            return []
        return self.state.dedup.pending

    @property
    def buckets(self) -> BucketPlan:
        kept = frozenset(self.kept_keys)
        opts = self.bucket_options
        if self._planned is None or self._planned[0] != kept or self._planned[1] != opts:
            ratios = (self.aspect_ratios[key] for key in kept)
            plan = (
                buckets_for_ratios(ratios, opts.ar_buckets, self.batch_size, self.uses_of_each_image, self.resolutions)
                if opts.ar_buckets
                else plan_buckets(
                    ratios, self.batch_size, self.uses_of_each_image, self.resolutions,
                    max_buckets=opts.max_buckets, min_bucket_size=opts.min_bucket_size,
                )
            )
            self._planned = (kept, opts, plan)
        return self._planned[2]

    def _buckets_json(self) -> BucketsJson:
        self._replies_with_buckets += 1
        return serialize_buckets(
            self.buckets,
            self._replies_with_buckets,
            self.aspect_ratios,
            self.bucket_options,
            self.default_bucket_options,
        )

    def _options_json(self) -> OptionsJson:
        return {
            "dedup": bool(self.base_state.options.dedup),
            "addMissingTags": self.base_state.options.add_missing_tags,
            "includeQuality": bool(self.state.quality_tiers),
            "whiteBgLossWeight": self.runtime.white_bg_loss_weight,
            "logoClean": self.base_state.options.logo_clean,
            "subjectCrop": self.base_state.options.subject_crop,
        }

    def _aspect_ratio_of(self, record: Record) -> float:
        if record.crop_box is not None:
            x1, y1, x2, y2 = record.crop_box
            return (x2 - x1) / max(1, y2 - y1)
        parent_key = record.parent_key or record.key
        if (cached := self.aspect_ratios.get(parent_key)) is not None:
            return cached
        return record_aspect_ratio(self.dataset_dir, record)

    def _final_bucket_sizes(self) -> dict[str, str]:
        kept = self.final_state.kept_records
        if not kept:
            return {}
        if not self.post_dedup_passes:
            plan = self.buckets
            ratios = [self.aspect_ratios[record.key] for record in kept]
        else:
            ratios = [self._aspect_ratio_of(record) for record in kept]
            keyed_ratios = tuple((record.key, ratio) for record, ratio in zip(kept, ratios))
            opts = self.bucket_options
            if self._final_planned is None or self._final_planned[0] != keyed_ratios or self._final_planned[1] != opts:
                plan = (
                    buckets_for_ratios(ratios, opts.ar_buckets, self.batch_size, self.uses_of_each_image, self.resolutions)
                    if opts.ar_buckets
                    else plan_buckets(
                        ratios, self.batch_size, self.uses_of_each_image, self.resolutions,
                        max_buckets=opts.max_buckets, min_bucket_size=opts.min_bucket_size,
                    )
                )
                self._final_planned = (keyed_ratios, opts, plan)
            else:
                plan = self._final_planned[2]
        if not plan.aspect_ratios:
            return {}
        bucket_indices = plan.buckets_of(ratios)
        labels = [
            " · ".join(f"{w}×{h}" for w, h in plan.sizes_of(ratio))
            for ratio in plan.aspect_ratios
        ]
        return {record.key: labels[index] for record, index in zip(kept, bucket_indices)}

    def _final_preview_json(self) -> list[FinalSampleJson]:
        return serialize_final_preview(self.final_state, self._raw_by_key, self._final_bucket_sizes())

    def _serialized_images(self, keys: Sequence[str] | None = None) -> dict[str, ImageJson]:
        by_key = self.active_by_key
        selected = by_key.keys() if keys is None else (key for key in keys if key in by_key)
        return {key: serialize_image(by_key[key], self.state, self._kb_by_key[key]) for key in selected}

    def _delta(self, changed_keys: Sequence[str] | None, summary: str) -> DeltaJson:
        return {
            "images": self._serialized_images(changed_keys),
            "actions": serialize_actions(
                self.final_state,
                can_undo=bool(self.undo_stack),
                can_redo=bool(self.redo_stack),
            ),
            "groups": serialize_groups(self.state),
            "buckets": self._buckets_json(),
            "finalPreview": self._final_preview_json(),
            "summary": summary,
        }

    def page_data(self) -> PageJson:
        with self.lock:
            newest_first = sorted(self.state.active_records, key=lambda record: -record.id)
            return {
                "dataset": self.dataset_dir.name,
                "options": self._options_json(),
                "qualityChoices": serialize_quality_choices(self.state),
                "images": [
                    serialize_image(record, self.state, self._kb_by_key[record.key])
                    for record in newest_first
                ],
                "actions": serialize_actions(
                    self.final_state,
                    can_undo=bool(self.undo_stack),
                    can_redo=bool(self.redo_stack),
                ),
                "groups": serialize_groups(self.state),
                "autoDropped": serialize_auto_dropped(self.state, self._raw_by_key, self._kb_by_key),
                "infoTags": TAGS_THAT_HELP_CHOOSING_BETWEEN_DUPLICATES,
                "buckets": self._buckets_json(),
                "finalPreview": self._final_preview_json(),
            }

    def image_path(self, key: str) -> Path | None:
        record = self._raw_by_key.get(key)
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

    def mask_path(self, key: str) -> Path | None:
        if key not in self._raw_by_key:
            return None
        raw_mask = self.dataset_dir / RAW_MASKS_DIR / f"{key}.png"
        if raw_mask.is_file():
            return raw_mask
        with self.lock:
            candidate = self.state.mask_paths.get(key) or self.state.detected_mask_paths.get(key)
        return candidate if candidate is not None and candidate.is_file() else None

    def _final_record(self, key: str) -> tuple[Record, Path] | None:
        with self.lock:
            excluded = self.final_state.excluded_keys
            record = next(
                (
                    item
                    for item in self.final_state.active_records
                    if item.key == key and (
                        item.key not in excluded
                        or item.is_crop
                        or self.final_state.is_excluded_original_only(item.key)
                    )
                ),
                None,
            )
            if record is None:
                return None
            source = self.final_state.source_image_path(record)
        return (record, source) if source.is_file() else None

    def final_thumbnail_path(self, key: str) -> Path | None:
        found = self._final_record(key)
        if found is None:
            return None
        record, source = found
        original = self.dataset_dir / record.file
        if record.crop_box is None and source == original:
            return self.thumbnail_path(record.parent_key or record.key)
        version = final_preview_version(source, record.crop_box)
        target = self.thumbnail_dir / FINAL_THUMB_DIR / f"{key}_{version}.webp"
        if not target.is_file():
            try:
                _make_thumbnail(source, target, crop_box=record.crop_box)
            except (OSError, ValueError):
                return source
        return target

    def final_image_path(self, key: str) -> Path | None:
        found = self._final_record(key)
        if found is None:
            return None
        record, source = found
        if record.crop_box is None:
            return source
        version = final_preview_version(source, record.crop_box)
        target = self.thumbnail_dir / FINAL_FULL_DIR / f"{key}_{version}.webp"
        if not target.is_file():
            try:
                _make_cropped_preview(source, target, record.crop_box)
            except (OSError, ValueError):
                return source
        return target

    def final_mask_path(self, key: str) -> Path | None:
        with self.lock:
            compiled = self.final_state.compiled.get(key)
            candidate = compiled.mask_path if compiled is not None else self.final_state.mask_paths.get(key)
        return candidate if candidate is not None and candidate.is_file() else None

    def _push_undo(self) -> None:
        self.undo_stack.append(list(self.curation.actions))
        if len(self.undo_stack) > MAX_UNDO_DEPTH:
            self.undo_stack.pop(0)
        self.redo_stack.clear()

    def _diff_keys(self, before: DatasetState, after: DatasetState) -> list[str]:
        before_by_key = {record.key: record for record in before.active_records}
        after_by_key = {record.key: record for record in after.active_records}
        changed: list[str] = []
        for key, record in after_by_key.items():
            prev = before_by_key.get(key)
            if (
                prev != record
                or before.excluded_reasons.get(key) != after.excluded_reasons.get(key)
                or before.removed_tags_by_key.get(key) != after.removed_tags_by_key.get(key)
                or before.added_tags_by_key.get(key) != after.added_tags_by_key.get(key)
                or before.quality_tier_by_key.get(key) != after.quality_tier_by_key.get(key)
                or before.quality_raw_by_key.get(key) != after.quality_raw_by_key.get(key)
                or (key in before.quality_edited_keys) != (key in after.quality_edited_keys)
                or before.white_bg_override.get(key) != after.white_bg_override.get(key)
                or before.mask_paths.get(key) != after.mask_paths.get(key)
                or before.compiled.get(key) != after.compiled.get(key)
            ):
                changed.append(key)
        return changed

    def act(self, body: RequestBody) -> DeltaJson:
        raw_commands: list[str]
        if isinstance(command := body.get("command"), str):
            raw_commands = [command]
        elif _is_list_of_strings(commands := body.get("commands")) and commands:
            raw_commands = commands
        else:
            raise BadRequest("需要 command 或 commands")

        try:
            canonical_commands = [format_action(parse_action(cmd)) for cmd in raw_commands]
        except ActionError as e:
            raise BadRequest(str(e)) from e

        with self.lock:
            before_state = self.state
            before_final = self.final_state
            self._push_undo()
            self.curation.actions = append_and_compact(
                self.curation.actions,
                canonical_commands,
                baseline_excluded=self._after_preset_state.excluded_keys,
                preserve_auto_resets=self._preset_has_overrides,
            )
            self.state, self.final_state = self._recompute()
            self.curation.save(self.dataset_dir)
            changed = self._diff_keys(before_state, self.state)
            changed_final = self._diff_keys(before_final, self.final_state)
            affected = len(set(changed) | set(changed_final))
            summary = f"已执行 {len(canonical_commands)} 条指令（影响 {affected} 张）"
            return self._delta(changed, summary)

    def history(self, body: RequestBody) -> DeltaJson:
        op = body.get("op")
        with self.lock:
            before_state = self.state
            if op == "undo":
                if not self.undo_stack:
                    return self._delta([], "没有可撤销的操作")
                self.redo_stack.append(list(self.curation.actions))
                self.curation.actions = self.undo_stack.pop()
                summary = "已撤销"
            elif op == "redo":
                if not self.redo_stack:
                    return self._delta([], "没有可重做的操作")
                self.undo_stack.append(list(self.curation.actions))
                self.curation.actions = self.redo_stack.pop()
                summary = "已重做"
            elif op == "remove":
                index = body.get("index")
                if (
                    not isinstance(index, int)
                    or isinstance(index, bool)
                    or not 0 <= index < len(self.curation.actions)
                ):
                    raise BadRequest("index")
                self._push_undo()
                removed = self.curation.actions.pop(index)
                summary = f"已移除指令: {removed}"
            elif op == "clear":
                if not self.curation.actions:
                    return self._delta([], "指令已为空")
                self._push_undo()
                self.curation.actions.clear()
                summary = "已清空数据集指令"
            else:
                raise BadRequest("op")
            self.state, self.final_state = self._recompute()
            self.curation.save(self.dataset_dir)
            changed = self._diff_keys(before_state, self.state)
            return self._delta(changed, summary)

    def confirm(self, body: RequestBody) -> JsonObject:
        index = body.get("group")
        groups = self.state.dedup.groups if self.state.dedup is not None else []
        if not isinstance(index, int) or isinstance(index, bool) or not 0 <= index < len(groups):
            raise BadRequest("group")
        with self.lock:
            self.curation.confirmed_pairs |= set(groups[index].pairs)
            self.state, self.final_state = self._recompute()
            self.curation.save(self.dataset_dir)
            return {"groups": serialize_groups(self.state), "buckets": self._buckets_json()}

    def compute_preview(self, body: RequestBody) -> JsonObject:
        del body
        with self.lock:
            if self.post_dedup_passes:
                run_passes(self._after_dedup_state, self.post_dedup_passes, self._compute_runtime)
                self.final_state = run_passes(
                    self._after_dedup_state,
                    (*self.post_dedup_passes, *self.compile_passes),
                    self.runtime,
                )
            return {
                "finalPreview": self._final_preview_json(),
                "summary": f"最终预览已更新（{len(self.final_state.kept_records)} 张）",
            }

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
                if (
                    not isinstance(max_b, int)
                    or isinstance(max_b, bool)
                    or not 1 <= max_b <= MAX_UI_BUCKETS
                    or not isinstance(min_s, int)
                    or isinstance(min_s, bool)
                    or not 0 <= min_s <= MAX_MIN_BUCKET_SIZE
                ):
                    raise BadRequest("buckets")
                updated = BucketOptions(max_buckets=max_b, min_bucket_size=min_s, ar_buckets=())
            self.bucket_options = updated
            self.curation.bucket_options = None if updated == self.default_bucket_options else updated
            self.curation.save(self.dataset_dir)
            return {"buckets": self._buckets_json(), "finalPreview": self._final_preview_json()}
