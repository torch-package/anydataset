from __future__ import annotations

from enum import auto
from importlib import import_module

from typing import Any, Callable, cast

from ._enum import _StrEnum
from ._spec import Spec


class Preset(_StrEnum):
    MNIST = auto()
    CIFAR10 = auto()
    CVSS_T = auto()
    EMILIA = auto()
    COVOST2 = auto()
    FLEURS = auto()
    LIBRISPEECH_ASR = auto()
    LIBRITTS = auto()
    COMMON_VOICE = auto()
    ESC50 = auto()
    NSYNTH = auto()
    FSD50K = auto()
    SEED_TTS = auto()
    UNIST = auto()
    WMT19 = auto()

    def spec(self, split: str | None = None, **load_options: Any) -> Spec:
        registry = import_module("..presets.registry", __package__)
        _preset_spec = cast(Callable[..., Spec], getattr(registry, "_preset_spec"))
        return _preset_spec(self, split=split, **load_options)
