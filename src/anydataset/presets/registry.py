from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import TYPE_CHECKING, Any, Callable, Protocol, cast

from ..types._spec import Spec
from ..types.item import Transforms

if TYPE_CHECKING:
    from ..dataset.abc import AnyDataset


class _Preset(Protocol):
    @property
    def value(self) -> str: ...


@dataclass(frozen=True)
class _PresetRegistration:
    module: str
    dataset_type: str


_PRESETS: dict[str, _PresetRegistration] = {
    "mnist": _PresetRegistration("mnist", "MNIST"),
    "cifar10": _PresetRegistration("cifar10", "CIFAR10"),
    "fleurs": _PresetRegistration("fleurs", "Fleurs"),
    "librispeech_asr": _PresetRegistration(
        "librispeech_asr",
        "LibriSpeechASR",
    ),
    "common_voice": _PresetRegistration("common_voice", "CommonVoice"),
    "esc50": _PresetRegistration("esc50", "ESC50"),
    "nsynth": _PresetRegistration("nsynth", "NSynth"),
    "fsd50k": _PresetRegistration("fsd50k", "FSD50K"),
    "wmt19": _PresetRegistration("wmt19", "WMT19"),
}


def _preset_spec(
    preset: _Preset,
    split: str | None = None,
    **load_options: Any,
) -> Spec:
    _, module = _load(preset)
    create_spec = cast("Callable[..., Spec]", getattr(module, "create_spec"))
    return create_spec(split=split, **load_options)


def _create_map_preset(
    preset: _Preset,
    split: str | None = None,
    transforms: Transforms | None = None,
    **load_options: Any,
) -> AnyDataset:
    registration, module = _load(preset)
    dataset_type = cast(
        Callable[..., Any],
        getattr(module, registration.dataset_type),
    )
    return dataset_type(split=split, transforms=transforms, **load_options)


def _load(preset: _Preset) -> tuple[_PresetRegistration, ModuleType]:
    registration = _PRESETS.get(preset.value)
    if registration is None:
        raise ValueError(f"Unsupported preset: {preset!r}.")
    return registration, import_module(f".{registration.module}", __package__)


def _load_export(name: str) -> Any:
    for registration in _PRESETS.values():
        if registration.dataset_type == name:
            module = import_module(f".{registration.module}", __package__)
            return getattr(module, name)
    raise AttributeError(f"module 'anydataset.presets' has no attribute {name!r}")


def _preset_values() -> frozenset[str]:
    return frozenset(_PRESETS)
