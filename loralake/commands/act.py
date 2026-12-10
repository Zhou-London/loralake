from collections.abc import Sequence
from dataclasses import replace

from ..core.config import Config
from ..core.console import confirm_or_cancel, console, info, kv, kv_table, ok, section, warn
from ..core.dataset import available_records, require_dataset
from ..core.errors import CommandError, ExitCode
from ..preprocess.passes.action import (
    ActionError,
    ActionPass,
    ActionVerb,
    action_help_text,
    append_and_compact,
    format_action,
    format_action_display,
    migrate_legacy_curation,
    parse_action,
    parse_action_tokens,
)
from ..preprocess.pipeline import DatasetState, PassRuntime, run_passes
from ..preprocess.state import REVIEW_FILE, Curation
from ..preprocess.strategies.anima import anima_action_passes, anima_signal_passes
from ..presets import Preset

SAMPLE_KEYS_SHOWN = 8
HELP_SUBCOMMANDS = frozenset({"help", "-h", "--help"})


def _parse_positive_count(token: str, label: str) -> int:
    try:
        value = int(token)
    except ValueError as e:
        raise CommandError(f"{label} must be a positive integer, got {token!r}") from e
    if value <= 0:
        raise CommandError(f"{label} must be a positive integer, got {value}")
    return value


def _evaluate_states(
    dataset: str,
    preset: Preset,
    config: Config,
) -> tuple[DatasetState, DatasetState, Curation]:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    records = available_records(dataset_dir)
    if not records:
        raise CommandError("no available images")
    curation = migrate_legacy_curation(Curation.load(dataset_dir), records)
    select_no_dedup = replace(preset.select, dedup=False)
    runtime = PassRuntime(
        cache_dir=config.cache_dir,
        compute_missing=False,
        white_bg_loss_weight=preset.train.dataset.white_bg_loss_weight,
    )
    initial = DatasetState.from_records(dataset_dir, records, curation, select_no_dedup)
    after_signals = run_passes(
        initial,
        anima_signal_passes(
            select_no_dedup,
            preset.caption,
            white_bg_loss_weight=preset.train.dataset.white_bg_loss_weight,
        ),
        runtime,
    )
    after_preset = run_passes(after_signals, anima_action_passes(select_no_dedup.actions, ()), runtime)
    after_review = run_passes(after_preset, anima_action_passes((), curation.actions), runtime)
    return after_preset, after_review, curation


def _list_actions(dataset: str, preset: Preset, config: Config) -> ExitCode:
    _, after_review, _ = _evaluate_states(dataset, preset, config)
    preset_outcomes = [item for item in after_review.action_outcomes if item.source == "preset"]
    review_outcomes = [item for item in after_review.action_outcomes if item.source == "review"]

    kv_table([(
        "dataset",
        f"{after_review.dataset_dir} ({len(after_review.records):,} total, "
        f"{len(after_review.kept_records):,} kept, {len(after_review.excluded_keys):,} excluded)",
    )])
    section("Preset actions (YAML preprocess.actions)")
    if not preset_outcomes:
        info("  none")
    else:
        for index, outcome in enumerate(preset_outcomes, start=1):
            console.print(f"  [dim]P{index}.[/] {format_action_display(outcome.command)}  [dim]({outcome.summary})[/]")

    section(f"Dataset actions ({REVIEW_FILE})")
    if not review_outcomes:
        info("  none")
    else:
        for index, outcome in enumerate(review_outcomes, start=1):
            console.print(f"  [dim]{index}.[/] {format_action_display(outcome.command)}  [dim]({outcome.summary})[/]")
    return ExitCode.OK


def _undo_actions(dataset: str, raw_args: Sequence[str], assume_yes: bool, config: Config) -> ExitCode:
    if len(raw_args) > 2:
        raise CommandError("usage: llk --act <dataset> undo [count]")
    count = 1 if len(raw_args) == 1 else _parse_positive_count(raw_args[1], "undo count")
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    records = available_records(dataset_dir)
    curation = migrate_legacy_curation(Curation.load(dataset_dir), records)
    if not curation.actions:
        info(f"no actions to undo in {REVIEW_FILE}")
        return ExitCode.OK
    removed = curation.actions[-count:]
    section("Undo actions")
    for cmd in removed:
        console.print(f"  [red]-[/] {format_action_display(cmd)}")
    confirm_or_cancel(f"Update {dataset_dir / REVIEW_FILE}?", assume_yes)
    curation.actions = curation.actions[:-len(removed)]
    curation.save(dataset_dir)
    ok(f"undid {len(removed)} action(s) ({len(curation.actions)} remaining)")
    return ExitCode.OK


def _remove_action(dataset: str, raw_args: Sequence[str], assume_yes: bool, config: Config) -> ExitCode:
    if len(raw_args) != 2:
        raise CommandError("usage: llk --act <dataset> remove <index>")
    index = _parse_positive_count(raw_args[1], "action index")
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    records = available_records(dataset_dir)
    curation = migrate_legacy_curation(Curation.load(dataset_dir), records)
    if index > len(curation.actions):
        raise CommandError(f"index {index} out of range ({len(curation.actions)} action(s) total)")
    target = curation.actions[index - 1]
    kv("remove", f"#{index}  {format_action_display(target)}")
    confirm_or_cancel(f"Update {dataset_dir / REVIEW_FILE}?", assume_yes)
    curation.actions.pop(index - 1)
    curation.save(dataset_dir)
    ok(f"removed #{index} ({len(curation.actions)} remaining)")
    return ExitCode.OK


def _clear_actions(dataset: str, assume_yes: bool, config: Config) -> ExitCode:
    dataset_dir = require_dataset(dataset, config.dataset_dir)
    records = available_records(dataset_dir)
    curation = migrate_legacy_curation(Curation.load(dataset_dir), records)
    if not curation.actions:
        info(f"no actions in {REVIEW_FILE}")
        return ExitCode.OK
    confirm_or_cancel(f"Clear all {len(curation.actions)} action(s) in {dataset_dir / REVIEW_FILE}?", assume_yes)
    curation.actions.clear()
    curation.save(dataset_dir)
    ok("cleared dataset actions")
    return ExitCode.OK


def act(dataset: str, raw_args: Sequence[str], preset: Preset, assume_yes: bool, config: Config) -> ExitCode:
    if not raw_args or raw_args[0].lower() in HELP_SUBCOMMANDS:
        console.print(action_help_text())
        section("Management")
        console.print("  list | undo [N] | remove <index> | clear")
        section("Examples")
        console.print('  llk --act <dataset> "add-tag my_tag --tag-all 1girl,witch_hat"')
        console.print("  llk --act <dataset> -- exclude --tag-any chibi,sketch")
        return ExitCode.OK

    sub = raw_args[0].lower()
    if sub == "list":
        return _list_actions(dataset, preset, config)
    if sub == "undo":
        return _undo_actions(dataset, raw_args, assume_yes, config)
    if sub == "remove":
        return _remove_action(dataset, raw_args, assume_yes, config)
    if sub == "clear":
        return _clear_actions(dataset, assume_yes, config)

    try:
        command = parse_action(raw_args[0]) if len(raw_args) == 1 else parse_action_tokens(raw_args)
    except ActionError as e:
        raise CommandError(str(e), hint="run 'llk --act <dataset> help' for verbs and selectors") from e

    after_preset, after_review, curation = _evaluate_states(dataset, preset, config)
    runtime = PassRuntime(
        cache_dir=config.cache_dir,
        compute_missing=False,
        white_bg_loss_weight=preset.train.dataset.white_bg_loss_weight,
    )
    after_new = ActionPass(command, source="review").run(after_review, runtime)
    outcome = after_new.action_outcomes[-1]

    if command.selector.is_key_only and not outcome.matched_keys:
        raise CommandError("none of the specified --keys exist in the dataset; nothing saved")

    rows: list[tuple[str, str]] = [
        ("action", f"[bold]{format_action_display(outcome.command)}[/]"),
        ("effect", f"{outcome.summary} ({len(after_new.kept_records):,} kept, {len(after_new.excluded_keys):,} excluded)"),
    ]
    sample_keys = sorted(outcome.changed_keys or outcome.matched_keys)
    if sample_keys:
        shown = ", ".join(sample_keys[:SAMPLE_KEYS_SHOWN])
        more = f" ... ({len(sample_keys)} total)" if len(sample_keys) > SAMPLE_KEYS_SHOWN else ""
        rows.append(("samples", f"{shown}{more}"))
    kv_table(rows)
    if not sample_keys and not command.selector.is_key_only:
        warn("no images currently match (will still apply to future additions)")

    confirm_or_cancel(f"Save to {after_review.dataset_dir / REVIEW_FILE}?", assume_yes)
    preset_has_overrides = any(
        parse_action(cmd).verb in (ActionVerb.SET_QUALITY, ActionVerb.SET_WHITE_BG)
        for cmd in preset.select.actions
    )
    curation.actions = append_and_compact(
        curation.actions,
        [format_action(command)],
        baseline_excluded=after_preset.excluded_keys,
        preserve_auto_resets=preset_has_overrides,
    )
    curation.save(after_review.dataset_dir)
    ok(f"saved to {after_review.dataset_dir / REVIEW_FILE} ({len(curation.actions)} action(s))")
    return ExitCode.OK
