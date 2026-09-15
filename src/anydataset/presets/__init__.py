from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .registry import _load_export

if TYPE_CHECKING:
    from .aishell_1 import AIShell1 as AIShell1
    from .aishell_3 import AIShell3 as AIShell3
    from .cifar10 import CIFAR10 as CIFAR10
    from .common_voice import CommonVoice as CommonVoice
    from .covost2 import CoVoST2 as CoVoST2
    from .cvss_t import CVSST as CVSST
    from .emilia import Emilia as Emilia
    from .esc50 import ESC50 as ESC50
    from .fleurs import Fleurs as Fleurs
    from .fsd50k import FSD50K as FSD50K
    from .gigaspeech import GigaSpeech as GigaSpeech
    from .hifitts_2 import HiFiTTS2 as HiFiTTS2
    from .librispeech_asr import LibriSpeechASR as LibriSpeechASR
    from .libritts import LibriTTS as LibriTTS
    from .lj_speech import LJSpeech as LJSpeech
    from .mnist import MNIST as MNIST
    from .nsynth import NSynth as NSynth
    from .seed_tts import SeedTTS as SeedTTS
    from .tedlium import TEDLIUM as TEDLIUM
    from .unist import UniST as UniST
    from .vctk import VCTK as VCTK
    from .voxpopuli import VoxPopuli as VoxPopuli
    from .wenetspeech import WenetSpeech as WenetSpeech
    from .wenetspeech4tts import WenetSpeech4TTS as WenetSpeech4TTS
    from .yodas import YODAS as YODAS, YODASArchive as YODASArchive
    from .yodas import YODASCatalog as YODASCatalog
    from .wmt19 import WMT19 as WMT19

__all__ = [
    "AIShell1",
    "AIShell3",
    "CIFAR10",
    "CommonVoice",
    "CoVoST2",
    "CVSST",
    "Emilia",
    "ESC50",
    "FSD50K",
    "Fleurs",
    "GigaSpeech",
    "HiFiTTS2",
    "LibriSpeechASR",
    "LibriTTS",
    "LJSpeech",
    "MNIST",
    "NSynth",
    "SeedTTS",
    "TEDLIUM",
    "UniST",
    "VCTK",
    "VoxPopuli",
    "WenetSpeech",
    "WenetSpeech4TTS",
    "YODAS",
    "YODASArchive",
    "YODASCatalog",
    "WMT19",
]


def __getattr__(name: str) -> Any:
    value = _load_export(name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()).union(__all__))
