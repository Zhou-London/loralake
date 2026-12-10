from dataclasses import dataclass, replace

from ..pipeline import DatasetState, PassRuntime
from ..tags import is_protected_anchor_tag


@dataclass(frozen=True)
class AnchorProtectionPass:
    name: str = "anchor_protection"

    def run(self, state: DatasetState, runtime: PassRuntime = PassRuntime()) -> DatasetState:
        del runtime
        if not state.compiled:
            return state
        updated = {
            key: replace(
                sample,
                protected_tags=tuple(tag for tag in sample.shufflable if is_protected_anchor_tag(tag)),
            )
            for key, sample in state.compiled.items()
        }
        return replace(state, compiled=updated)
