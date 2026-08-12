from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .audio_tokenizer import AudioTokenizerProvider, audio_view_for_tokenizer
    from .audio_tokenizer_binding import (
        AudioTokenizerSpec,
        AudioTokenizerStreamSpec,
        PinnedAudioTokenizerFactory,
    )
    from .bicodec import BiCodecProvider
    from .cosyvoice_tts import CosyVoiceTTSProvider, PairedCosyVoiceTTSProvider
    from .glm4 import GLM4Provider
    from .longcat import LongCatProvider
    from .moss_tts import MossTTSProvider
    from .qwen_tts import QwenTTSProvider
    from .source_reference_tts import (
        SourceReferenceTTSBackend,
        SourceReferenceTTSProvider,
    )
    from .spark_tts import SparkTTSProvider
    from .translation import (
        TranslationBackend,
        TranslationProvider,
        TranslationProviderFactory,
        translation_request,
    )
    from .waveform_file import (
        OpusEncoder,
        WaveformFileEncoder,
        WaveformToFileProvider,
    )
    from .whisper import WhisperASRProvider

__all__ = [
    "AudioTokenizerProvider",
    "AudioTokenizerSpec",
    "AudioTokenizerStreamSpec",
    "BiCodecProvider",
    "CosyVoiceTTSProvider",
    "GLM4Provider",
    "LongCatProvider",
    "MossTTSProvider",
    "OpusEncoder",
    "PairedCosyVoiceTTSProvider",
    "PinnedAudioTokenizerFactory",
    "QwenTTSProvider",
    "SourceReferenceTTSBackend",
    "SourceReferenceTTSProvider",
    "SparkTTSProvider",
    "TranslationBackend",
    "TranslationProvider",
    "TranslationProviderFactory",
    "WhisperASRProvider",
    "WaveformFileEncoder",
    "WaveformToFileProvider",
    "audio_view_for_tokenizer",
    "translation_request",
]

_PROVIDER_MODULES = {
    "AudioTokenizerProvider": ".audio_tokenizer",
    "AudioTokenizerSpec": ".audio_tokenizer_binding",
    "AudioTokenizerStreamSpec": ".audio_tokenizer_binding",
    "BiCodecProvider": ".bicodec",
    "CosyVoiceTTSProvider": ".cosyvoice_tts",
    "GLM4Provider": ".glm4",
    "LongCatProvider": ".longcat",
    "MossTTSProvider": ".moss_tts",
    "PairedCosyVoiceTTSProvider": ".cosyvoice_tts",
    "PinnedAudioTokenizerFactory": ".audio_tokenizer_binding",
    "QwenTTSProvider": ".qwen_tts",
    "SourceReferenceTTSBackend": ".source_reference_tts",
    "SourceReferenceTTSProvider": ".source_reference_tts",
    "SparkTTSProvider": ".spark_tts",
    "TranslationBackend": ".translation",
    "TranslationProvider": ".translation",
    "TranslationProviderFactory": ".translation",
    "translation_request": ".translation",
    "WhisperASRProvider": ".whisper",
    "OpusEncoder": ".waveform_file",
    "WaveformFileEncoder": ".waveform_file",
    "WaveformToFileProvider": ".waveform_file",
    "audio_view_for_tokenizer": ".audio_tokenizer",
}


def __getattr__(name: str) -> Any:
    module_name = _PROVIDER_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted((*globals(), *__all__))
