from dataclasses import replace
from pathlib import Path
from typing import cast

import pytest

from loralake.core.buckets import BucketPlan
from loralake.core.errors import ExitCode
from loralake.train import diffpipe, session
from loralake.train.diffpipe import (CollectedAdapter, RemovedCaches, caches_in_use, collect_adapters,
                                     exclusive_view_access, prepare_and_hold_view, remove_stale_caches)
from loralake.train.layout import RunLayout
from loralake.train.models import AnimaModels
from loralake.train.preview import Previewer
from loralake.train.settings import TrainSettings
from loralake.visual.settings import VisualSettings

CACHED_FILE_SIZE = 100
OF_BUCKETS_USED_NOW = ("ar_frames_0.703_1", "cache_0.703x864x1216x1", "metadata/grouped_metadata_0.703_1",
                       "ar_frames_1.115_1", "cache_1.115x1088x976x1", "metadata/grouped_metadata_1.115_1")
OF_BUCKETS_USED_BEFORE = ("ar_frames_0.704_1", "cache_0.704x864x1216x1", "metadata/grouped_metadata_0.704_1",
                          "ar_frames_1.407_1")
OF_OTHER_RESOLUTIONS = ("cache_0.703x432x608x1", "cache_1.115x816x720x1")
NOT_OF_ANY_BUCKET = ("uncond_text_embeddings_1", "metadata/metadata_intermediate", "something_else_0.704_1")
FILE_LISTS_OF_THE_LAST_TRAINING = ("metadata.arrow", "metadata_00000_of_00008.arrow", "metadata_00007_of_00008.arrow")
OTHER_METADATA_FILES = ("grouping_keys.json", "metadata_with_captions.arrow")
BUCKETS = BucketPlan(aspect_ratios=(0.7034395973154363, 1.1145723336853222), images=(8, 4), batch_size=4, dropped=0,
                     mean_crop=0.0)


def _view_with_caches(tmp_path: Path) -> Path:
    for directory in (*OF_BUCKETS_USED_NOW, *OF_BUCKETS_USED_BEFORE, *OF_OTHER_RESOLUTIONS, *NOT_OF_ANY_BUCKET):
        cached = tmp_path / "cache" / "anima" / directory / "shard" / "data.bin"
        cached.parent.mkdir(parents=True)
        cached.write_bytes(bytes(CACHED_FILE_SIZE))
    for file in (*FILE_LISTS_OF_THE_LAST_TRAINING, *OTHER_METADATA_FILES):
        (tmp_path / "cache" / "anima" / "metadata" / file).write_bytes(b"[]")
    return tmp_path


def _metadata_files(view_dir: Path) -> set[str]:
    return {file.name for file in (view_dir / "cache" / "anima" / "metadata").iterdir() if file.is_file()}


def _cache_directories(view_dir: Path) -> set[str]:
    model_cache = view_dir / "cache" / "anima"
    return {directory.parent.relative_to(model_cache).as_posix() for directory in model_cache.rglob("shard")}


def test_only_caches_of_buckets_that_are_no_longer_used_are_removed(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    unused = (*OF_BUCKETS_USED_BEFORE, *OF_OTHER_RESOLUTIONS)
    assert remove_stale_caches(view_dir, BUCKETS) == RemovedCaches(
        directories=len(unused), size=len(unused) * CACHED_FILE_SIZE)
    assert _cache_directories(view_dir) == {*OF_BUCKETS_USED_NOW, *NOT_OF_ANY_BUCKET}
    assert _metadata_files(view_dir) == set(OTHER_METADATA_FILES)
    assert remove_stale_caches(view_dir, BUCKETS) == RemovedCaches(directories=0, size=0)


def test_latents_of_every_resolution_in_use_are_kept(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    at_three_resolutions = replace(BUCKETS, resolutions=(512, 768, 1024))
    assert remove_stale_caches(view_dir, at_three_resolutions) == RemovedCaches(
        directories=len(OF_BUCKETS_USED_BEFORE), size=len(OF_BUCKETS_USED_BEFORE) * CACHED_FILE_SIZE)
    assert _cache_directories(view_dir) == {*OF_BUCKETS_USED_NOW, *OF_OTHER_RESOLUTIONS, *NOT_OF_ANY_BUCKET}


def test_file_lists_of_the_last_training_are_removed_so_fewer_images_than_shards_can_be_listed(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    remove_stale_caches(view_dir, BUCKETS)
    assert _metadata_files(view_dir).isdisjoint(FILE_LISTS_OF_THE_LAST_TRAINING)
    assert (view_dir / "cache" / "anima" / "metadata" / "metadata_intermediate").is_dir()


def test_caches_are_left_alone_while_another_training_uses_them(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    with caches_in_use(view_dir):
        assert remove_stale_caches(view_dir, BUCKETS) is None
        assert _cache_directories(view_dir) >= set(OF_BUCKETS_USED_BEFORE)
        assert _metadata_files(view_dir) >= set(FILE_LISTS_OF_THE_LAST_TRAINING)
    assert remove_stale_caches(view_dir, BUCKETS) is not None


def test_a_view_that_was_never_trained_on_has_nothing_to_remove(tmp_path: Path) -> None:
    assert remove_stale_caches(tmp_path, BUCKETS) == RemovedCaches(directories=0, size=0)


def test_preparing_a_view_locks_out_concurrent_mutations_until_training_releases_it(tmp_path: Path) -> None:
    view_dir = _view_with_caches(tmp_path)
    prepared: list[str] = []
    with prepare_and_hold_view(view_dir, lambda: prepared.append("first"), BUCKETS) as removed:
        assert removed is not None
        assert prepared == ["first"]
        with exclusive_view_access(view_dir) as can_modify:
            assert not can_modify
        with prepare_and_hold_view(view_dir, lambda: prepared.append("second"), BUCKETS) as busy:
            assert busy is None
        assert prepared == ["first"]
    with exclusive_view_access(view_dir) as can_modify_after:
        assert can_modify_after


class _FakePreviewer:
    def __init__(self, events: list[str] | None = None) -> None:
        self.events = events if events is not None else []
        self.started = False
        self.stopped = False
        self.notifying = True
        self.requested: list[tuple[Path | None, str]] = []
        self.releases = 0
        self.waited = 0

    def start(self) -> None:
        self.started = True
        self.events.append("previewer.start")

    def stop(self) -> None:
        self.stopped = True
        self.events.append("previewer.stop")

    def stop_notifying(self) -> None:
        self.notifying = False

    def request(self, lora: Path | None, label: str) -> None:
        self.requested.append((lora, label))
        self.events.append(f"previewer.request:{label}")

    def release_training_after_queued_previews(self) -> None:
        self.releases += 1

    def wait_for_queued_previews(self) -> None:
        self.waited += 1
        self.events.append("previewer.wait")


def _write_saved_adapter(layout: RunLayout, step_dir: str, *, in_progress: bool = False) -> Path:
    directory = layout.checkpoints / "session1" / step_dir
    directory.mkdir(parents=True, exist_ok=True)
    adapter = directory / diffpipe.ADAPTER_FILE
    adapter.write_bytes(b"lora")
    if in_progress:
        (directory / diffpipe.ADAPTER_BEING_WRITTEN_MARKER).mkdir()
    return adapter


def test_collect_adapters_and_session_skip_previews_before_sample_start_step(tmp_path: Path) -> None:
    layout = RunLayout(tmp_path / "run_a")
    layout.root.mkdir()
    settings = TrainSettings(max_steps=1000, sample_count=2, sample_start_step=600)
    previewer = _FakePreviewer()
    uploaded: list[str] = []
    on_saved = session._after_each_save(layout, settings, uploaded.append, cast(Previewer, previewer))

    _write_saved_adapter(layout, "step400")
    _write_saved_adapter(layout, "step500", in_progress=True)
    on_saved("step 400")
    assert layout.intermediate_lora(400).is_file()
    assert not layout.intermediate_lora(500).exists()
    assert uploaded == ["step 400"]
    assert previewer.requested == []
    assert previewer.releases == 1

    _write_saved_adapter(layout, "step600")
    on_saved("step 600")
    assert layout.intermediate_lora(600).is_file()
    assert uploaded == ["step 400", "step 600"]
    assert previewer.requested == [(layout.intermediate_lora(600), "step 600")]
    assert previewer.releases == 2

    _write_saved_adapter(layout, "step1000")
    assert collect_adapters(layout, final_step=1000) == [CollectedAdapter(layout.final_lora, 1000)]
    assert layout.final_lora.is_file()


@pytest.mark.parametrize(("sample_start_step", "expect_final_preview"), [
    (1000, True),
    (1200, False),
])
def test_run_session_gates_final_previews_by_sample_start_step(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, sample_start_step: int,
        expect_final_preview: bool) -> None:
    layout = RunLayout(tmp_path / "run_b")
    layout.root.mkdir()
    settings = TrainSettings(max_steps=1000, sample_count=2, sample_start_step=sample_start_step, sample_baseline=False)
    previewer = _FakePreviewer()
    monkeypatch.setattr(session, "_train", lambda *_args, **_kwargs: ExitCode.OK)

    exit_code = session.run_session(
        layout, settings, VisualSettings(), BUCKETS, resume_from=None, uploader=None,
        previewer=cast(Previewer, previewer),
    )
    assert exit_code == ExitCode.OK
    assert previewer.started and previewer.stopped and not previewer.notifying
    if expect_final_preview:
        assert previewer.requested == [(layout.final_lora, "final")]
        assert previewer.waited == 1
    else:
        assert previewer.requested == []
        assert previewer.waited == 0


def test_baseline_preview_job_uses_base_model_and_step_zero_filename(tmp_path: Path) -> None:
    layout = RunLayout(tmp_path / "run_base")
    models = AnimaModels(tmp_path / "dit.safetensors", tmp_path / "qwen3.safetensors", tmp_path / "vae.safetensors")
    settings = TrainSettings(sample_count=2, sample_seeds=(7, 8), sample_steps=20, sample_cfg=4.5)
    previewer = Previewer(layout, models, settings, (832, 1248), ("1girl, solo", "1boy"), on_rendered=None)

    job = previewer._job(None)
    assert job["lora"] is None
    assert [image["file"] for image in job["images"]] == [
        str((layout.samples / "run_base-000000-1.png").resolve()),
        str((layout.samples / "run_base-000000-2.png").resolve()),
    ]
    assert layout.sample_image(None, 1).name < layout.sample_image(layout.intermediate_lora(200), 1).name


def test_run_session_renders_baseline_before_training_and_skips_on_resume(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    layout = RunLayout(tmp_path / "run_c")
    layout.root.mkdir()
    settings = TrainSettings(max_steps=1000, sample_count=2, sample_start_step=600, sample_baseline=True)

    events: list[str] = []
    previewer = _FakePreviewer(events)

    def fake_train(*_args: object, **_kwargs: object) -> int:
        events.append("train")
        return ExitCode.OK

    monkeypatch.setattr(session, "_train", fake_train)
    assert session.run_session(
        layout, settings, VisualSettings(), BUCKETS, resume_from=None, uploader=None,
        previewer=cast(Previewer, previewer),
    ) == ExitCode.OK
    assert events == [
        "previewer.start",
        "previewer.request:baseline",
        "previewer.wait",
        "train",
        "previewer.request:final",
        "previewer.wait",
        "previewer.stop",
    ]
    assert previewer.requested == [(None, "baseline"), (layout.final_lora, "final")]

    resume_events: list[str] = []
    resumed_previewer = _FakePreviewer(resume_events)

    def fake_resume_train(*_args: object, **_kwargs: object) -> int:
        resume_events.append("train")
        return ExitCode.OK

    monkeypatch.setattr(session, "_train", fake_resume_train)
    assert session.run_session(
        layout, settings, VisualSettings(), BUCKETS,
        resume_from=diffpipe.TrainingState("session1", 400), uploader=None,
        previewer=cast(Previewer, resumed_previewer),
    ) == ExitCode.OK
    assert resume_events == [
        "previewer.start",
        "train",
        "previewer.request:final",
        "previewer.wait",
        "previewer.stop",
    ]
