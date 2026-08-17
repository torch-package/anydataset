from __future__ import annotations

import json
import pickle
import subprocess
import sys

import pytest
import torch
from anytrain.audio.codec import AudioCodeSpec, AudioCodeStreamSpec
from anytrain.audio.codec.spec import AudioBackendIdentity

from anydataset.provider import (
    AudioTokenizerProvider,
    AudioTokenizerSpec,
    AudioTokenizerStreamSpec,
    PinnedAudioTokenizerFactory,
)
from anydataset.types import AudioView


class _Tokenizer:
    def __init__(self, spec: AudioCodeSpec) -> None:
        self.code_spec = spec

    def tokenize(self, audio: torch.Tensor, sample_rate: int) -> torch.Tensor:
        del sample_rate
        return torch.zeros((audio.shape[0], 1, 1), dtype=torch.int64)


def test_descriptor_and_provider_id_do_not_import_anytrain() -> None:
    code = """
import json
import sys
from anydataset.provider import (
    AudioTokenizerSpec,
    AudioTokenizerStreamSpec,
    PinnedAudioTokenizerFactory,
)
from anydataset.types import AudioView
factory = PinnedAudioTokenizerFactory(
    preset='glm4',
    artifact='artifact',
    revision='revision',
    spec=AudioTokenizerSpec(
        sample_rate=16000,
        streams=(AudioTokenizerStreamSpec('rvq_0', 16384, frame_rate=12.5),),
    ),
    output=AudioView.GLM4,
)
print(json.dumps({'loaded': any(name == 'anytrain' or name.startswith('anytrain.') for name in sys.modules), 'id': factory.provider_id}))
"""
    output = subprocess.check_output([sys.executable, "-c", code], text=True)
    result = json.loads(output)

    assert not result["loaded"]
    assert result["id"].startswith("audio-tokenizer-v1:")


def test_factory_validates_real_structured_spec_and_loads_lazily(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anytrain.audio.codec as codec

    code_spec = AudioCodeSpec(
        sample_rate=16_000,
        streams=(
            AudioCodeStreamSpec("semantic", 8192, frame_rate=50.0),
            AudioCodeStreamSpec("global", 4096, fixed_units=32),
        ),
    )
    factory = _bicodec_factory()
    loads: list[tuple[str, str]] = []
    monkeypatch.setattr(
        codec,
        "audio_backend_identity",
        lambda _preset: AudioBackendIdentity(
            "bicodec",
            "SparkAudio/Spark-TTS-0.5B",
            "642071559bfc6346c2359d19dcb6be3f9dd8a05d",
        ),
    )
    monkeypatch.setattr(codec, "audio_spec", lambda _preset: code_spec)
    monkeypatch.setattr(
        codec,
        "load_audio_tokenizer",
        lambda preset, *, device: (
            loads.append((preset, device)) or _Tokenizer(code_spec)
        ),
    )

    provider = factory("cpu")

    assert isinstance(provider, AudioTokenizerProvider)
    assert loads == [("bicodec", "cpu")]


def test_factory_detects_fixed_units_drift_before_model_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import anytrain.audio.codec as codec

    factory = _bicodec_factory()
    monkeypatch.setattr(
        codec,
        "audio_backend_identity",
        lambda _preset: AudioBackendIdentity(
            "bicodec",
            "SparkAudio/Spark-TTS-0.5B",
            "642071559bfc6346c2359d19dcb6be3f9dd8a05d",
        ),
    )
    monkeypatch.setattr(
        codec,
        "audio_spec",
        lambda _preset: AudioCodeSpec(
            sample_rate=16_000,
            streams=(
                AudioCodeStreamSpec("semantic", 8192, frame_rate=50.0),
                AudioCodeStreamSpec("global", 4096, fixed_units=16),
            ),
        ),
    )
    monkeypatch.setattr(
        codec,
        "load_audio_tokenizer",
        lambda *_args, **_kwargs: pytest.fail("model load must not run"),
    )

    with pytest.raises(RuntimeError, match="spec does not match"):
        factory("cpu")


def test_published_v1_provider_identities_remain_stable() -> None:
    factories = {
        "bicodec": _bicodec_factory(),
        "glm4": PinnedAudioTokenizerFactory(
            preset="glm4",
            artifact="zai-org/glm-4-voice-tokenizer",
            revision=(
                "a5f2404e63c84e92f5238908e1706316324ebafa+anytrain-batched-chunked-v1"
            ),
            spec=AudioTokenizerSpec(
                sample_rate=16_000,
                streams=(
                    AudioTokenizerStreamSpec(
                        "rvq_0",
                        16_384,
                        frame_rate=12.5,
                    ),
                ),
            ),
            output=AudioView.GLM4,
            implementation_id="anytrain-glm4-chunked-padded-batch-v2",
        ),
        "longcat": PinnedAudioTokenizerFactory(
            preset="longcat",
            artifact="meituan-longcat/LongCat-Audio-Codec",
            revision="5c2493c6c68959bd9ad4b06cc3df9292fc1d670f",
            spec=AudioTokenizerSpec(
                sample_rate=16_000,
                streams=(
                    AudioTokenizerStreamSpec("semantic", 8192, frame_rate=16_000 / 960),
                    AudioTokenizerStreamSpec("rvq_0", 8100, frame_rate=16_000 / 960),
                    AudioTokenizerStreamSpec("rvq_1", 8100, frame_rate=16_000 / 960),
                    AudioTokenizerStreamSpec("rvq_2", 8100, frame_rate=16_000 / 960),
                ),
            ),
            output=AudioView.LONGCAT,
        ),
    }

    assert factories["bicodec"].provider_id == (
        "audio-tokenizer-v1:"
        "bf8d62dd2a2b986c1a993adea2f33991186f5e3c5804080c010c54314322a224"
    )
    assert factories["glm4"].provider_id == (
        "audio-tokenizer-v1:"
        "87beb6a619005ca8d982744355b30f1c71703b47fec3d7c73dfd07432553a4c6"
    )
    assert factories["longcat"].provider_id == (
        "audio-tokenizer-v1:"
        "f15d0c9a6632329845554b77a84c633d752121930e6888565e50087c3f9f9bd7"
    )


def test_descriptor_is_picklable_and_rejects_wrong_output_binding() -> None:
    factory = _bicodec_factory()

    assert pickle.loads(pickle.dumps(factory)) == factory
    with pytest.raises(ValueError, match="bound to 'bicodec'"):
        PinnedAudioTokenizerFactory(
            preset="bicodec",
            artifact=None,
            revision=None,
            spec=factory.spec,
            output=AudioView.LONGCAT,
        )


def _bicodec_factory() -> PinnedAudioTokenizerFactory:
    return PinnedAudioTokenizerFactory(
        preset="bicodec",
        artifact="SparkAudio/Spark-TTS-0.5B",
        revision="642071559bfc6346c2359d19dcb6be3f9dd8a05d",
        spec=AudioTokenizerSpec(
            sample_rate=16_000,
            streams=(
                AudioTokenizerStreamSpec("semantic", 8192, frame_rate=50.0),
                AudioTokenizerStreamSpec("global", 4096, fixed_units=32),
            ),
        ),
        output=AudioView.BICODEC,
    )
