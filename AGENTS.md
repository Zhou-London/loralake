# Coding Conventions

## 1. Self-Explanatory Code

- Express intent, invariants, and domain constraints through structure, types, named constants, and small cohesive functions rather than comments or external docs.
- Replace magic values and inline explanations with descriptive constants or predicate helpers (e.g. `JPEG_SIGNATURE`, `PNG_ALPHA_COLOR_TYPES`, `_is_comfy_weight_group(...)`).
- Prefer composing small named domain sets over grouping items with inline section comments.

## 2. Cross-File Naming Consistency

- Use one canonical name for each domain concept across modules, function signatures, dataclass fields, and local variables.
- Canonical vocabulary in `loralake`:
  - Paths & datasets: `dataset_dir`, `view_dir`, `cache_dir`, `paths`
  - Samples & state: `record`, `records`, `curation`, `options`, `state` (`DatasetState`), `runtime` (`PassRuntime`)
  - Pass pipeline: `blocked_tags`, `rejected_tags`, `protected_tags`, `quality_raw`, `quality_tags`, `has_transparent_background`
  - Avoid mixing synonyms for the same concept (e.g. do not mix `is_alpha_cutout` / `is_cutout` with `has_transparent_background`, `raw_quality` / `quality_tag` with `quality_raw`, or `ctx` with `state` when `ctx` already denotes `typer.Context`).

## 3. Minimal Comments

- Avoid comments and redundant docstrings unless strictly necessary.
- Never write comments that restate what the code does or explain constraints that can be encoded in names or types.
- Only keep brief comments for non-obvious external invariants that code alone cannot express (e.g. pretrained checkpoint weight key names that must stay fixed, third-party/PyTorch/CUDA workarounds, or empirical calibration references).

## 4. Strict Python Type Annotations

- Every Python function, method, class field, and module-level collection in `loralake/` and `tests/` must carry complete, strict type annotations.
- Never introduce `Any` (`disallow_any_explicit = true`); use `Protocol`, `TypedDict`, `@dataclass(frozen=True)`, `type` aliases, and `object` + `TypeGuard` instead.
- All changes must pass strict `mypy` and `pytest` (including package and `preprocess/` internal layering checks in `tests/test_layering.py`).

## 5. Architectural Boundaries

- Top-level unidirectional layers: `core` ← `visual` ← `{download, preprocess, train, transfer}` ← `presets` ← `manifest` ← `commands` ← `cli`.
- Inside `loralake/preprocess/` (Compiler Pass architecture):
  - `tags.py`, `fingerprint.py`, `state.py`, `pipeline.py` are shared preprocess core primitives and state contracts.
  - `passes/` contains self-contained, pluggable `DatasetPass` modules (each owns its cache, optional model load/unload, and `DatasetState -> DatasetState` transform); passes must stay model-agnostic and never depend on `strategies/` or `review.py`.
  - `strategies/` composes `passes/` plus model-specific passes (e.g. `AnimaCaptionPass`) and never depends on `review.py`.
  - `review.py` adapts `passes/` and `state.py` for the interactive `--review` UI and never depends on `strategies/`.
