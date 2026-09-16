from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from types import ModuleType
from typing import Any, Callable, cast

from ..types._spec import Spec
from ..types.item import Transforms
from ..types.preset import Preset
from ..permissions import WritePermissions


@dataclass(frozen=True)
class _PresetRegistration:
    module: str
    dataset_type: str


_PRESETS: dict[Preset, _PresetRegistration] = {
    Preset.AISHELL_1: _PresetRegistration("aishell_1", "AIShell1"),
    Preset.AISHELL_3: _PresetRegistration("aishell_3", "AIShell3"),
    Preset.MNIST: _PresetRegistration("mnist", "MNIST"),
    Preset.CIFAR10: _PresetRegistration("cifar10", "CIFAR10"),
    Preset.CVSS_T: _PresetRegistration("cvss_t", "CVSST"),
    Preset.EMILIA: _PresetRegistration("emilia", "Emilia"),
    Preset.COVOST2: _PresetRegistration("covost2", "CoVoST2"),
    Preset.FLEURS: _PresetRegistration("fleurs", "Fleurs"),
    Preset.GIGASPEECH: _PresetRegistration("gigaspeech", "GigaSpeech"),
    Preset.HIFITTS2: _PresetRegistration("hifitts_2", "HiFiTTS2"),
    Preset.LIBRISPEECH_ASR: _PresetRegistration(
        "librispeech_asr",
        "LibriSpeechASR",
    ),
    Preset.LIBRITTS: _PresetRegistration("libritts", "LibriTTS"),
    Preset.LJ_SPEECH: _PresetRegistration("lj_speech", "LJSpeech"),
    Preset.COMMON_VOICE: _PresetRegistration("common_voice", "CommonVoice"),
    Preset.ESC50: _PresetRegistration("esc50", "ESC50"),
    Preset.NSYNTH: _PresetRegistration("nsynth", "NSynth"),
    Preset.FSD50K: _PresetRegistration("fsd50k", "FSD50K"),
    Preset.SEED_TTS: _PresetRegistration("seed_tts", "SeedTTS"),
    Preset.TEDLIUM: _PresetRegistration("tedlium", "TEDLIUM"),
    Preset.UNIST: _PresetRegistration("unist", "UniST"),
    Preset.VCTK: _PresetRegistration("vctk", "VCTK"),
    Preset.VOXPOPULI: _PresetRegistration("voxpopuli", "VoxPopuli"),
    Preset.WENETSPEECH: _PresetRegistration("wenetspeech", "WenetSpeech"),
    Preset.WENETSPEECH4TTS: _PresetRegistration(
        "wenetspeech4tts",
        "WenetSpeech4TTS",
    ),
    Preset.YODAS: _PresetRegistration("yodas", "YODAS"),
    Preset.WMT19: _PresetRegistration("wmt19", "WMT19"),
}


def _preset_spec(
    preset: Preset,
    split: str | None = None,
    **load_options: Any,
) -> Spec:
    _, module = _load(preset)
    create_spec = cast("Callable[..., Spec]", getattr(module, "create_spec"))
    return create_spec(split=split, **load_options)


def _create_map_preset(
    preset: Preset,
    split: str | None = None,
    transforms: Transforms | None = None,
    cache_permissions: WritePermissions | None = None,
    **load_options: Any,
) -> Any:
    registration, module = _load(preset)
    dataset_type = cast(
        Callable[..., Any],
        getattr(module, registration.dataset_type),
    )
    return dataset_type(
        split=split,
        transforms=transforms,
        cache_permissions=cache_permissions,
        **load_options,
    )


def _load(preset: Preset) -> tuple[_PresetRegistration, ModuleType]:
    registration = _PRESETS.get(preset)
    if registration is None:
        raise ValueError(f"Unsupported preset: {preset!r}.")
    return registration, import_module(f".{registration.module}", __package__)


def _load_export(name: str) -> Any:
    if name in {"YODASArchive", "YODASCatalog"}:
        module = import_module(".yodas", __package__)
        return getattr(module, name)
    for registration in _PRESETS.values():
        if registration.dataset_type == name:
            module = import_module(f".{registration.module}", __package__)
            return getattr(module, name)
    raise AttributeError(f"module 'anydataset.presets' has no attribute {name!r}")
