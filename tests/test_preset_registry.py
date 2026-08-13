from __future__ import annotations

from anydataset.presets.registry import _PRESETS
from anydataset.types import Preset


def test_preset_registry_has_exact_typed_coverage() -> None:
    assert set(_PRESETS) == set(Preset)
