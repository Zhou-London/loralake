import ast
from pathlib import Path

import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "loralake"
LAYERS_FROM_THE_BOTTOM = (
    {"core"},
    {"visual"},
    {"download", "preprocess", "train", "transfer"},
    {"presets"},
    {"manifest"},
    {"commands"},
    {"cli"},
)
UNITS = set().union(*LAYERS_FROM_THE_BOTTOM)
RUN_OUTSIDE_THE_PACKAGE = {"train/guard.py": "在训练进程里单独运行", "train/sample.py": "在 ComfyUI 的进程里单独运行"}


def _layer_of(unit: str) -> int:
    return next(index for index, layer in enumerate(LAYERS_FROM_THE_BOTTOM) if unit in layer)


def _unit_of(module_path: Path) -> str:
    return module_path.relative_to(PACKAGE).parts[0].removesuffix(".py")


def _imported_units(module_path: Path) -> set[str]:
    depth_in_package = len(module_path.relative_to(PACKAGE).parts)
    imported = set()
    for node in ast.walk(ast.parse(module_path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ImportFrom) and node.level == depth_in_package:
            names = [node.module] if node.module else [alias.name for alias in node.names]
            imported |= {name.split(".")[0] for name in names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.module.startswith("loralake."):
            imported.add(node.module.split(".")[1])
    return imported & UNITS


MODULES = sorted(path for path in PACKAGE.rglob("*.py") if path.name not in ("__init__.py", "__main__.py"))


@pytest.mark.parametrize("module_path", MODULES, ids=lambda path: str(path.relative_to(PACKAGE)))
def test_modules_only_depend_on_lower_layers(module_path: Path) -> None:
    unit = _unit_of(module_path)
    for imported in _imported_units(module_path) - {unit}:
        assert _layer_of(imported) < _layer_of(unit), f"{unit} 不应依赖 {imported}"


@pytest.mark.parametrize("relative_path", RUN_OUTSIDE_THE_PACKAGE)
def test_scripts_run_outside_the_package_import_nothing_from_it(relative_path: str) -> None:
    tree = ast.parse((PACKAGE / relative_path).read_text(encoding="utf-8"))
    relative_imports = [node for node in ast.walk(tree) if isinstance(node, ast.ImportFrom) and node.level > 0]
    assert not relative_imports


PREPROCESS_PACKAGE = PACKAGE / "preprocess"
PREPROCESS_ALLOWED_DEPS: dict[str, set[str]] = {
    "core_preprocess": set(),
    "passes": {"core_preprocess"},
    "strategies": {"core_preprocess", "passes"},
    "review": {"core_preprocess", "passes"},
}


def _preprocess_zone(parts: tuple[str, ...]) -> str | None:
    if not parts:
        return None
    head = parts[0].removesuffix(".py")
    if head in ("tags", "fingerprint", "state", "pipeline"):
        return "core_preprocess"
    if head == "passes":
        return "passes"
    if head == "strategies":
        return "strategies"
    if head == "review":
        return "review"
    return None


def _imported_preprocess_zones(module_path: Path) -> set[str]:
    rel = module_path.relative_to(PREPROCESS_PACKAGE)
    current_pkg_parts = rel.parts[:-1]
    zones: set[str] = set()
    for node in ast.walk(ast.parse(module_path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.ImportFrom):
            continue
        target_parts: tuple[str, ...] | None = None
        if node.level > 0:
            up = node.level - 1
            if up > len(current_pkg_parts):
                continue
            base = current_pkg_parts[:len(current_pkg_parts) - up]
            if node.module:
                target_parts = base + tuple(node.module.split("."))
            else:
                for alias in node.names:
                    if (zone := _preprocess_zone(base + (alias.name,))) is not None:
                        zones.add(zone)
                continue
        elif node.module and node.module.startswith("loralake.preprocess."):
            target_parts = tuple(node.module.removeprefix("loralake.preprocess.").split("."))
        if target_parts is not None and (zone := _preprocess_zone(target_parts)) is not None:
            zones.add(zone)
    return zones


PREPROCESS_MODULES = sorted(
    path for path in PREPROCESS_PACKAGE.rglob("*.py")
    if path.name not in ("__init__.py", "__main__.py")
)


@pytest.mark.parametrize("module_path", PREPROCESS_MODULES,
                         ids=lambda path: str(path.relative_to(PREPROCESS_PACKAGE)))
def test_preprocess_internal_zones_only_depend_on_allowed_zones(module_path: Path) -> None:
    zone = _preprocess_zone(module_path.relative_to(PREPROCESS_PACKAGE).parts)
    assert zone is not None, f"未归类的 preprocess 模块: {module_path}"
    allowed = PREPROCESS_ALLOWED_DEPS[zone] | {zone}
    for imported in _imported_preprocess_zones(module_path):
        assert imported in allowed, f"preprocess/{zone} ({module_path.name}) 不应依赖 preprocess/{imported}"
