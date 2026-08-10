from __future__ import annotations

from enum import StrEnum, auto

from typing import Any

from ._spec import Spec


class Preset(StrEnum):
    MNIST = auto()
    CIFAR10 = auto()
    FLEURS = auto()
    LIBRISPEECH_ASR = auto()
    COMMON_VOICE = auto()
    ESC50 = auto()
    NSYNTH = auto()
    FSD50K = auto()
    WMT19 = auto()

    def spec(self, split: str | None = None, **load_options: Any) -> Spec:
        from ..presets.registry import _preset_spec

        return _preset_spec(self, split=split, **load_options)


def _validate_preset_registry() -> None:
    from ..presets.registry import _preset_values

    if _preset_values() != frozenset(preset.value for preset in Preset):
        raise RuntimeError("Preset registry must contain every Preset member.")


_validate_preset_registry()
