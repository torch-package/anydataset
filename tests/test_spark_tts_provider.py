from __future__ import annotations

from types import SimpleNamespace
from collections.abc import Sequence
from typing import Any, ClassVar, cast

import torch

from anydataset.dataset.collate import collate_fn
from anydataset.provider.spark_tts import SparkTTSProvider
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioReq,
    AudioView,
    FileBytes,
    Modality,
    Role,
    TextItem,
    TextReq,
    TextView,
)
from anytrain.tts import TTSOptions
import anytrain.tts.spark as spark_module


class FakeSparkTTS:
    loaded: ClassVar[FakeSparkTTS | None] = None

    def __init__(self) -> None:
        self.calls: list[dict[str, object]] = []
        type(self).loaded = self

    @classmethod
    def from_pretrained(cls, *_args: object, **_kwargs: object) -> FakeSparkTTS:
        return cls()

    def synthesize(
        self,
        texts: Sequence[str],
        options: TTSOptions,
        *,
        reference_audios: Sequence[Any],
    ) -> list[SimpleNamespace]:
        self.calls.append(
            {
                "texts": list(texts),
                "prompt_texts": list(cast(Sequence[str], options.prompt_text)),
                "references": list(reference_audios),
            }
        )
        return [
            SimpleNamespace(
                waveform=torch.tensor([[float(index)]]),
                sample_rate=16_000,
                duration=1 / 16_000,
            )
            for index in range(len(texts))
        ]


def test_spark_provider_uses_aligned_reference_audio_and_text(monkeypatch) -> None:
    monkeypatch.setattr(spark_module, "SparkTTS", FakeSparkTTS)
    provider = SparkTTSProvider(
        reference_role=Role.SOURCE,
        target_role=Role.TARGET,
        device="cpu",
        options=TTSOptions(temperature=0.7, extra={"top_k": 20}),
    )
    batch = collate_fn(
        {
            (Role.SOURCE, Modality.TEXT): TextReq(views=frozenset({TextView.TEXT})),
            (Role.SOURCE, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.WAVEFORM})
            ),
            (Role.TARGET, Modality.TEXT): TextReq(views=frozenset({TextView.TEXT})),
        }
    )(
        [
            {
                (Role.SOURCE, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "source one"}
                ),
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={
                        AudioView.WAVEFORM: (
                            torch.tensor([[1.0, 2.0]]),
                            16_000,
                        )
                    }
                ),
                (Role.TARGET, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "target one"}
                ),
            },
            {
                (Role.SOURCE, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "source two"}
                ),
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={
                        AudioView.WAVEFORM: (
                            torch.tensor([[3.0]]),
                            16_000,
                        )
                    }
                ),
                (Role.TARGET, Modality.TEXT): TextItem(
                    views={TextView.TEXT: "target two"}
                ),
            },
        ]
    )

    outputs = provider.call_batch(batch)

    backend = FakeSparkTTS.loaded
    assert backend is not None
    assert backend.calls[0]["texts"] == ["target one", "target two"]
    assert backend.calls[0]["prompt_texts"] == ["source one", "source two"]
    references = backend.calls[0]["references"]
    assert isinstance(references, list)
    assert torch.equal(references[0].waveform, torch.tensor([[1.0, 2.0]]))
    assert torch.equal(references[1].waveform, torch.tensor([[3.0]]))
    assert isinstance(outputs, Sequence)
    assert len(outputs) == 2
    assert all(AudioMeta.SPEAKER_ID not in output.meta for output in outputs)


def test_spark_provider_rejects_missing_reference_role(monkeypatch) -> None:
    monkeypatch.setattr(spark_module, "SparkTTS", FakeSparkTTS)
    provider = SparkTTSProvider(target_role=Role.TARGET, device="cpu")
    batch = collate_fn(
        {
            (Role.TARGET, Modality.TEXT): TextReq(views=frozenset({TextView.TEXT})),
        }
    )(
        [
            {
                (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
            }
        ]
    )

    try:
        provider.call_batch(batch)
    except ValueError as exc:
        assert "reference_role" in str(exc)
    else:
        raise AssertionError("missing reference_role must fail")


def test_spark_provider_rejects_file_reference(monkeypatch) -> None:
    monkeypatch.setattr(spark_module, "SparkTTS", FakeSparkTTS)
    provider = SparkTTSProvider(
        reference_role=Role.SOURCE,
        target_role=Role.TARGET,
        device="cpu",
    )
    batch = collate_fn(
        {
            (Role.SOURCE, Modality.TEXT): TextReq(views=frozenset({TextView.TEXT})),
            (Role.SOURCE, Modality.AUDIO): AudioReq(views=frozenset({AudioView.FILE})),
            (Role.TARGET, Modality.TEXT): TextReq(views=frozenset({TextView.TEXT})),
        }
    )(
        [
            {
                (Role.SOURCE, Modality.TEXT): TextItem(views={TextView.TEXT: "source"}),
                (Role.SOURCE, Modality.AUDIO): AudioItem(
                    views={AudioView.FILE: FileBytes(b"audio", ".wav")}
                ),
                (Role.TARGET, Modality.TEXT): TextItem(views={TextView.TEXT: "target"}),
            }
        ]
    )

    try:
        provider.call_batch(batch)
    except ValueError as exc:
        assert "rejects AudioView.FILE" in str(exc)
    else:
        raise AssertionError("file reference must fail")


def test_spark_provider_accepts_call_local_prompt_text(monkeypatch) -> None:
    class FakeDirectSparkTTS:
        loaded: ClassVar[FakeDirectSparkTTS | None] = None

        def __init__(self) -> None:
            self.calls: list[tuple[str, str]] = []
            type(self).loaded = self

        @classmethod
        def from_pretrained(
            cls,
            *_args: object,
            **_kwargs: object,
        ) -> FakeDirectSparkTTS:
            return cls()

        def synthesize(
            self,
            text: str,
            options: TTSOptions,
            *,
            reference_audio: Any,
        ) -> SimpleNamespace:
            del reference_audio
            prompt_text = cast(str, options.prompt_text)
            self.calls.append((text, prompt_text))
            return SimpleNamespace(
                waveform=torch.tensor([[1.0]]),
                sample_rate=16_000,
                duration=1 / 16_000,
            )

    monkeypatch.setattr(spark_module, "SparkTTS", FakeDirectSparkTTS)
    provider = SparkTTSProvider(prompt_text="default prompt", device="cpu")

    output = provider.synthesize(
        {
            TextView.TEXT: "target",
            AudioView.WAVEFORM: (torch.tensor([[1.0, 2.0]]), 16_000),
        },
        prompt_text="call prompt",
    )

    backend = FakeDirectSparkTTS.loaded
    assert backend is not None
    assert backend.calls == [("target", "call prompt")]
    assert provider.prompt_text == "default prompt"
    assert isinstance(output, AudioItem)
