import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from loralake.commands.act import act
from loralake.core.config import Config
from loralake.core.dataset import METADATA_FILE, Record, available_records
from loralake.core.errors import CommandError, ExitCode
from loralake.preprocess.passes.action import (
    ActionCommand,
    ActionError,
    ActionPass,
    ActionVerb,
    Selector,
    append_and_compact,
    compact_actions,
    format_action,
    migrate_legacy_curation,
    parse_action,
)
from loralake.preprocess.pipeline import DatasetState, run_passes
from loralake.preprocess.state import REVIEW_FILE, Curation, SelectOptions
from loralake.presets import Preset


def _record(post_id: int, tags: dict[str, list[str]], *, width: int = 1024, height: int = 1024) -> Record:
    return Record("danbooru", post_id, f"danbooru_{post_id}.png", width=width, height=height, tags=tags)


@pytest.mark.parametrize("raw", [
    "exclude --tag-any ai-generated,lowres",
    "exclude --reason duplicate --keys danbooru_1,danbooru_2",
    "exclude --smaller-than 512",
    "exclude --missing-tag 1girl,solo --invert",
    "keep --keys danbooru_3",
    "add-tag elaina_hat,witch_hat --tag-all 1girl,witch_hat --tag-none chibi",
    "add-tag elaina --category character --keys danbooru_1",
    "remove-tag absurdres,*_background --white-bg",
    "set-quality 1 --keys danbooru_1",
    "set-quality 0 --quality-tier 3,4",
    "set-quality auto --excluded",
    "set-quality 'very aesthetic, masterpiece' --kept",
    "set-white-bg on --no-white-bg",
    "set-white-bg off --white-bg",
    "set-white-bg auto --keys danbooru_1",
    'exclude --reason brand_collab --tag-any "pizza-la,domino\'s_pizza,*_(pgr)"',
    'add-tag "jeanne_d\'arc" --tag-all "domino\'s_pizza" --tag-none "witch\'s_hat"',
    'remove-tag "domino\'s_pizza" --missing-tag "jeanne_d\'arc"',
])
def test_action_cli_syntax_round_trips(raw: str) -> None:
    parsed = parse_action(raw)
    formatted = format_action(parsed)
    assert parse_action(formatted) == parsed


def test_compact_actions_preserves_quotes_for_apostrophe_tags() -> None:
    compacted = append_and_compact(
        ['exclude --tag-any "pizza-la,domino\'s_pizza" --reason brand_collab'],
        ["exclude --keys danbooru_1"],
        baseline_excluded=frozenset(),
    )
    assert len(compacted) == 2
    assert parse_action(compacted[0]).selector.tags_any == ("pizza-la", "domino's_pizza")


@pytest.mark.parametrize(("bad", "pattern"), [
    ("", "cannot be empty"),
    ("drop --keys a", "unknown action"),
    ("exclude extra", "takes no positional arguments"),
    ("add-tag", "requires at least one tag"),
    ("add-tag bad_*", "wildcards"),
    ("add-tag smile --category unknown", "invalid --category"),
    ("keep --category general", "does not accept --category"),
    ("keep --reason manual", "does not accept --reason"),
    ("exclude --smaller-than 0", "must be > 0"),
    ("exclude --white-bg --no-white-bg", "mutually exclusive"),
    ("exclude --excluded --kept", "mutually exclusive"),
    ("set-quality", "requires one value"),
    ("set-white-bg maybe", "expects on, off, or auto"),
])
def test_invalid_action_commands_report_clear_errors(bad: str, pattern: str) -> None:
    with pytest.raises(ActionError, match=pattern):
        parse_action(bad)


def test_action_pass_chaining_override_and_selector_combinations(tmp_path: Path) -> None:
    records = (
        _record(1, {"general": ["1girl", "witch_hat", "lowres"]}),
        _record(2, {"general": ["1girl", "witch_hat", "chibi"]}, width=400, height=400),
        _record(3, {"general": ["1girl", "smile"]}),
    )
    initial = DatasetState.from_records(tmp_path, records, Curation(), SelectOptions(dedup=False))
    after = run_passes(initial, (
        ActionPass(parse_action("exclude --tag-any lowres"), source="preset"),
        ActionPass(parse_action("exclude --smaller-than 512"), source="preset"),
        ActionPass(parse_action("keep --keys danbooru_1"), source="review"),
        ActionPass(parse_action("add-tag hat_focus --tag-all 1girl,witch_hat --kept"), source="review"),
        ActionPass(parse_action("remove-tag smile --keys danbooru_3"), source="review"),
        ActionPass(parse_action("add-tag smile --keys danbooru_3"), source="review"),
    ))

    assert [record.key for record in after.kept_records] == ["danbooru_1", "danbooru_3"]
    assert after.excluded_keys == frozenset({"danbooru_2"})
    by_key = {record.key: record for record in after.records}
    assert "hat_focus" in by_key["danbooru_1"].all_tags
    assert "hat_focus" not in by_key["danbooru_2"].all_tags
    assert "smile" in by_key["danbooru_3"].all_tags
    assert "danbooru_3" not in after.removed_tags_by_key


def test_compact_actions_merges_adjacent_key_ops_without_crossing_predicate_barriers() -> None:
    raw = [
        "exclude --keys danbooru_1",
        "exclude --keys danbooru_2",
        "keep --keys danbooru_1",
        "add-tag foo --keys danbooru_1",
        "add-tag foo --keys danbooru_2",
        "exclude --tag-any chibi",
        "keep --keys danbooru_3",
        "exclude --keys danbooru_4",
    ]
    compacted = compact_actions([parse_action(cmd) for cmd in raw], baseline_excluded=frozenset())
    assert [format_action(cmd) for cmd in compacted] == [
        "exclude --keys danbooru_2",
        "add-tag foo --keys danbooru_1,danbooru_2",
        "exclude --tag-any chibi",
        "exclude --keys danbooru_4",
        "keep --keys danbooru_3",
    ]

    preserves_rescue = append_and_compact(
        ["exclude --keys danbooru_1"],
        ["keep --keys danbooru_1"],
        baseline_excluded=frozenset({"danbooru_1"}),
    )
    assert preserves_rescue == ["keep --keys danbooru_1"]


def test_legacy_curation_migrates_losslessly_into_actions(tmp_path: Path) -> None:
    records = [
        _record(1, {"general": ["1girl", "old_tag"], "character": ["elaina"]}),
        _record(2, {"general": ["1girl"]}),
        _record(3, {"general": ["1girl"]}),
    ]
    (tmp_path / REVIEW_FILE).write_text(json.dumps({
        "dropped": ["danbooru_2", "danbooru_3"],
        "dropped_as_duplicates": ["danbooru_2"],
        "reviewed": [["danbooru_1", "danbooru_2"]],
        "tags": {"danbooru_1": {"general": ["1girl", "new_tag"], "character": ["elaina"]}},
        "rejected_tags": {"danbooru_1": ["suggested_noise"]},
        "quality": {"danbooru_1": 1, "danbooru_3": "very aesthetic"},
    }), encoding="utf-8")

    loaded = Curation.load(tmp_path)
    assert loaded.legacy is not None
    migrated = migrate_legacy_curation(loaded, records)
    assert migrated.legacy is None
    assert migrated.confirmed_pairs == {("danbooru_1", "danbooru_2")}

    state = replace(
        DatasetState.from_records(tmp_path, records, migrated, SelectOptions(dedup=False)),
        suggested_tags={"danbooru_1": {"suggested_noise": 0.9}},
    )
    after = run_passes(state, tuple(ActionPass(parse_action(cmd), source="review") for cmd in migrated.actions))
    by_key = {record.key: record for record in after.records}
    assert after.excluded_keys == frozenset({"danbooru_2", "danbooru_3"})
    assert any(r.detail == "duplicate" for r in after.excluded_reasons["danbooru_2"])
    assert "new_tag" in by_key["danbooru_1"].all_tags
    assert "old_tag" not in by_key["danbooru_1"].all_tags
    assert "suggested_noise" in after.removed_tags_by_key["danbooru_1"]
    assert after.quality_raw_by_key["danbooru_3"] == "very aesthetic"


def test_cli_act_command_end_to_end(tmp_path: Path) -> None:
    ds_root = tmp_path / "datasets"
    ds = ds_root / "demo"
    ds.mkdir(parents=True)
    for post_id, tags in ((1, ["1girl", "witch_hat"]), (2, ["1girl", "chibi"]), (3, ["1girl"])):
        pixels = np.random.default_rng(post_id).integers(0, 256, (64, 64, 3), dtype=np.uint8)
        Image.fromarray(pixels).save(ds / f"danbooru_{post_id}.png")
        with (ds / METADATA_FILE).open("a", encoding="utf-8") as metadata:
            metadata.write(json.dumps({
                "site": "danbooru", "id": post_id, "file": f"danbooru_{post_id}.png",
                "width": 64, "height": 64, "tags": {"general": tags},
            }) + "\n")

    config = replace(
        Config.load(tmp_path / "no_config"),
        dataset_dir=ds_root,
        derived_dir=tmp_path / "derived",
        output_dir=tmp_path / "output",
        cache_dir=tmp_path / "cache",
    )
    preset = Preset(select=SelectOptions(actions=("exclude --tag-any chibi",)))

    assert act("demo", ["add-tag", "hat_tag", "--tag-all", "1girl,witch_hat"], preset, assume_yes=True, config=config) is ExitCode.OK
    assert act("demo", ["keep --keys danbooru_2"], preset, assume_yes=True, config=config) is ExitCode.OK
    assert Curation.load(ds).actions == [
        "add-tag hat_tag --tag-all 1girl,witch_hat",
        "keep --keys danbooru_2",
    ]
    assert act("demo", ["list"], preset, assume_yes=True, config=config) is ExitCode.OK

    assert act("demo", ["undo"], preset, assume_yes=True, config=config) is ExitCode.OK
    assert Curation.load(ds).actions == ["add-tag hat_tag --tag-all 1girl,witch_hat"]

    assert act("demo", ["remove", "1"], preset, assume_yes=True, config=config) is ExitCode.OK
    assert Curation.load(ds).actions == []

    with pytest.raises(CommandError, match="none of the specified --keys exist"):
        act("demo", ["exclude --keys danbooru_999"], preset, assume_yes=True, config=config)
