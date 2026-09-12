from __future__ import annotations

import unittest
from dataclasses import dataclass
from typing import Any, Callable

import torch
from anytrain.audio.codec import AudioCodeSpec, AudioCodeStreamSpec

from anydataset.dataset.collate import FieldGroup, FieldRef, collate_fn
from anydataset.provider import AudioTokenizerProvider
from anydataset.types import AudioItem, AudioReq, AudioView, FileBytes, Modality, Role


_AUDIO_REF = (Role.DEFAULT, Modality.AUDIO)


@dataclass(frozen=True)
class _PaddedCodes:
    codes: dict[str, torch.Tensor]
    lengths: object


class _Tokenizer:
    def __init__(
        self,
        spec: AudioCodeSpec,
        tokenize: Callable[[torch.Tensor, int], dict[str, torch.Tensor]],
    ) -> None:
        self.code_spec = spec
        self.calls: list[tuple[tuple[int, ...], int]] = []
        self._tokenize = tokenize

    def tokenize(
        self, audio: torch.Tensor, sample_rate: int
    ) -> dict[str, torch.Tensor]:
        self.calls.append((tuple(audio.shape), sample_rate))
        return self._tokenize(audio, sample_rate)


class _PaddedTokenizer(_Tokenizer):
    def __init__(self, *, invalid_lengths: bool = False) -> None:
        super().__init__(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 32, frame_rate=50.0),),
            ),
            lambda _audio, _rate: (_ for _ in ()).throw(
                AssertionError("ordinary tokenize must not be called")
            ),
        )
        self.invalid_lengths = invalid_lengths
        self.padded_calls: list[tuple[tuple[int, ...], int, tuple[int, ...]]] = []

    def tokenize_padded(
        self,
        audio: torch.Tensor,
        sample_rate: int,
        lengths: torch.Tensor,
    ) -> _PaddedCodes:
        self.padded_calls.append(
            (tuple(audio.shape), sample_rate, tuple(int(value) for value in lengths))
        )
        code_lengths = torch.div(lengths + 1, 2, rounding_mode="floor")
        if self.invalid_lengths:
            code_lengths = code_lengths + audio.size(-1)
        return _PaddedCodes(
            codes={"rvq_0": audio[:, 0, ::2].to(torch.int64)},
            lengths={"rvq_0": code_lengths},
        )


class _PaddedSemanticGlobalTokenizer(_Tokenizer):
    def __init__(self, *, invalid_fixed_lengths: bool = False) -> None:
        super().__init__(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(
                    AudioCodeStreamSpec("semantic", 32, frame_rate=50.0),
                    AudioCodeStreamSpec("global", 32, fixed_units=3),
                ),
            ),
            lambda _audio, _rate: (_ for _ in ()).throw(
                AssertionError("ordinary tokenize must not be called")
            ),
        )
        self.padded_calls = 0
        self.invalid_fixed_lengths = invalid_fixed_lengths

    def tokenize_padded(
        self,
        audio: torch.Tensor,
        sample_rate: int,
        lengths: torch.Tensor,
    ) -> _PaddedCodes:
        del sample_rate, lengths
        self.padded_calls += 1
        global_lengths = torch.tensor([3, 3], dtype=torch.int64)
        if self.invalid_fixed_lengths:
            global_lengths[0] = 2
        return _PaddedCodes(
            codes={
                "semantic": audio[:, 0, :4].to(torch.int64),
                "global": torch.arange(3, dtype=torch.int64).expand(audio.size(0), -1),
            },
            lengths={
                "semantic": torch.tensor([2, 4], dtype=torch.int64),
                "global": global_lengths,
            },
        )


class _BackendTokenizer(_Tokenizer):
    def __init__(self) -> None:
        super().__init__(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 32, frame_rate=50.0),),
            ),
            lambda audio, _rate: {"rvq_0": audio[:, 0].to(torch.int64)},
        )
        self.backend = torch.nn.Linear(1, 1)


class AudioTokenizerProviderTest(unittest.TestCase):
    def test_provider_rejects_file_view_without_parser_decode(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),),
            ),
            lambda _audio, _rate: {},
        )

        with self.assertRaisesRegex(ValueError, "requires AudioView.WAVEFORM"):
            AudioTokenizerProvider(tokenizer, AudioView.STABLE)(
                {AudioView.FILE: "audio.wav"}
            )

    def test_batch_provider_rejects_file_view_without_parser_decode(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),),
            ),
            lambda _audio, _rate: {},
        )
        batch = collate_fn({_AUDIO_REF: AudioReq(views=frozenset({AudioView.FILE}))})(
            ({_AUDIO_REF: AudioItem(views={AudioView.FILE: "audio.wav"})},)
        )

        with self.assertRaisesRegex(ValueError, "requires AudioView.WAVEFORM"):
            AudioTokenizerProvider(tokenizer, AudioView.STABLE).call_batch(batch)

    def test_provider_puts_module_backend_in_evaluation_mode(self):
        tokenizer = _BackendTokenizer()
        self.assertTrue(tokenizer.backend.training)

        AudioTokenizerProvider(tokenizer, AudioView.STABLE)

        self.assertFalse(tokenizer.backend.training)

    def test_provider_validates_output_layout_during_construction(self):
        frame = AudioCodeSpec(
            sample_rate=16_000,
            streams=(AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),),
        )
        semantic_acoustic = AudioCodeSpec(
            sample_rate=16_000,
            streams=(
                AudioCodeStreamSpec("semantic", 16, frame_rate=50.0),
                AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),
            ),
        )
        semantic_global = AudioCodeSpec(
            sample_rate=16_000,
            streams=(
                AudioCodeStreamSpec("semantic", 16, frame_rate=50.0),
                AudioCodeStreamSpec("global", 16, fixed_units=3),
            ),
        )
        cases = (
            (frame, AudioView.BICODEC, "semantic_global"),
            (semantic_acoustic, AudioView.STABLE, "frame"),
            (semantic_global, AudioView.LONGCAT, "semantic_acoustic"),
        )

        for spec, output, expected in cases:
            with self.subTest(output=output):
                tokenizer = _Tokenizer(spec, lambda _audio, _rate: {})
                with self.assertRaisesRegex(ValueError, expected):
                    AudioTokenizerProvider(tokenizer, output)

    def test_provider_rejects_non_token_output_view(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),),
            ),
            lambda _audio, _rate: {},
        )

        with self.assertRaisesRegex(ValueError, "not an audio-tokenizer output"):
            AudioTokenizerProvider(tokenizer, AudioView.WAVEFORM)

    def test_provider_rejects_file_view_before_tokenization(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),),
            ),
            lambda _audio, _rate: (_ for _ in ()).throw(
                AssertionError("tokenizer must not receive file input")
            ),
        )

        with self.assertRaisesRegex(
            ValueError, "requires AudioView.WAVEFORM.*decode AudioView.FILE"
        ):
            AudioTokenizerProvider(tokenizer, AudioView.STABLE)(
                {AudioView.FILE: FileBytes(b"audio", ".wav")}
            )

    def test_frame_streams_stack_on_codebook_axis(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(
                    AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),
                    AudioCodeStreamSpec("rvq_1", 16, frame_rate=50.0),
                ),
            ),
            lambda audio, _rate: {
                "rvq_0": audio[:, 0].to(torch.int64),
                "rvq_1": audio[:, 0].to(torch.int64) + 4,
            },
        )
        output = AudioTokenizerProvider(tokenizer, AudioView.STABLE)(
            {AudioView.WAVEFORM: (torch.tensor([1.0, 2.0, 3.0]), 16_000)}
        )
        self.assertEqual(tokenizer.calls, [((1, 1, 3), 16_000)])
        self.assertTrue(torch.equal(output, torch.tensor([[1, 5], [2, 6], [3, 7]])))

    def test_semantic_rvq_streams_form_semantic_acoustic_view(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(
                    AudioCodeStreamSpec("semantic", 16, frame_rate=50.0),
                    AudioCodeStreamSpec("rvq_0", 32, frame_rate=50.0),
                    AudioCodeStreamSpec("rvq_1", 32, frame_rate=50.0),
                ),
            ),
            lambda audio, _rate: {
                "semantic": audio[:, 0].to(torch.int64),
                "rvq_0": audio[:, 0].to(torch.int64) + 4,
                "rvq_1": audio[:, 0].to(torch.int64) + 8,
            },
        )
        output = AudioTokenizerProvider(tokenizer, AudioView.LONGCAT)(
            {AudioView.WAVEFORM: (torch.tensor([1.0, 2.0]), 16_000)}
        )
        self.assertEqual(set(output), {"semantic", "acoustic"})
        self.assertTrue(torch.equal(output["semantic"], torch.tensor([[1], [2]])))
        self.assertTrue(
            torch.equal(output["acoustic"], torch.tensor([[5, 9], [6, 10]]))
        )

    def test_semantic_global_streams_keep_independent_axes(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(
                    AudioCodeStreamSpec("semantic", 16, frame_rate=50.0),
                    AudioCodeStreamSpec("global", 16, fixed_units=3),
                ),
            ),
            lambda audio, _rate: {
                "semantic": audio[:, 0].to(torch.int64),
                "global": torch.tensor([[2, 3, 4]]).expand(audio.size(0), -1),
            },
        )
        output = AudioTokenizerProvider(tokenizer, AudioView.BICODEC)(
            {AudioView.WAVEFORM: (torch.tensor([1.0, 2.0]), 16_000)}
        )
        self.assertEqual(set(output), {"semantic", "global"})
        self.assertEqual(tuple(output["semantic"].shape), (2, 1))
        self.assertEqual(tuple(output["global"].shape), (3, 1))

    def test_fixed_frame_streams_stack_on_codebook_axis(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(
                    AudioCodeStreamSpec("left", 16, fixed_units=2),
                    AudioCodeStreamSpec("right", 16, fixed_units=2),
                ),
            ),
            lambda audio, _rate: {
                "left": torch.tensor([[1, 2]]).expand(audio.size(0), -1),
                "right": torch.tensor([[3, 4]]).expand(audio.size(0), -1),
            },
        )

        output = AudioTokenizerProvider(tokenizer, AudioView.STABLE)(
            {AudioView.WAVEFORM: (torch.tensor([1.0, 2.0, 3.0]), 16_000)}
        )

        self.assertTrue(torch.equal(output, torch.tensor([[1, 3], [2, 4]])))

    def test_fixed_acoustic_streams_keep_an_independent_axis(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(
                    AudioCodeStreamSpec("semantic", 16, frame_rate=50.0),
                    AudioCodeStreamSpec("rvq_0", 16, fixed_units=2),
                    AudioCodeStreamSpec("rvq_1", 16, fixed_units=2),
                ),
            ),
            lambda audio, _rate: {
                "semantic": audio[:, 0].to(torch.int64),
                "rvq_0": torch.tensor([[1, 2]]).expand(audio.size(0), -1),
                "rvq_1": torch.tensor([[3, 4]]).expand(audio.size(0), -1),
            },
        )

        output = AudioTokenizerProvider(tokenizer, AudioView.LONGCAT)(
            {AudioView.WAVEFORM: (torch.tensor([5.0, 6.0, 7.0]), 16_000)}
        )

        self.assertEqual(tuple(output["semantic"].shape), (3, 1))
        self.assertTrue(torch.equal(output["acoustic"], torch.tensor([[1, 3], [2, 4]])))

    def test_provider_rejects_wrong_fixed_unit_extent(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(
                    AudioCodeStreamSpec("semantic", 16, frame_rate=50.0),
                    AudioCodeStreamSpec("global", 16, fixed_units=3),
                ),
            ),
            lambda audio, _rate: {
                "semantic": audio[:, 0].to(torch.int64),
                "global": torch.tensor([[1, 2]]).expand(audio.size(0), -1),
            },
        )

        with self.assertRaisesRegex(ValueError, "exactly 3 fixed units"):
            AudioTokenizerProvider(tokenizer, AudioView.BICODEC)(
                {AudioView.WAVEFORM: (torch.tensor([1.0, 2.0]), 16_000)}
            )

    def test_batch_groups_by_rate_and_unpadded_length(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 32, frame_rate=50.0),),
            ),
            lambda audio, _rate: {"rvq_0": audio[:, 0].to(torch.int64)},
        )
        batch = _batch(
            _sample(torch.tensor([1.0, 2.0, 3.0]), 16_000),
            _sample(torch.tensor([4.0, 5.0]), 24_000),
            _sample(torch.tensor([6.0, 7.0, 8.0]), 16_000),
        )
        outputs = AudioTokenizerProvider(tokenizer, AudioView.STABLE).call_batch(batch)
        self.assertEqual(tokenizer.calls, [((2, 1, 3), 16_000), ((1, 1, 2), 24_000)])
        self.assertTrue(torch.equal(outputs[1][:, 0], torch.tensor([4, 5])))

    def test_padded_capability_batches_variable_lengths_once_per_rate(self):
        tokenizer = _PaddedTokenizer()
        batch = _batch(
            _sample(torch.tensor([1.0, 2.0, 3.0]), 16_000),
            _sample(torch.tensor([4.0, 5.0]), 16_000),
            _sample(torch.tensor([6.0, 7.0, 8.0, 9.0]), 16_000),
        )

        outputs = AudioTokenizerProvider(tokenizer, AudioView.STABLE).call_batch(batch)

        self.assertEqual(
            tokenizer.padded_calls,
            [((3, 1, 4), 16_000, (3, 2, 4))],
        )
        self.assertEqual(
            [tuple(output.shape) for output in outputs], [(2, 1), (1, 1), (2, 1)]
        )
        self.assertTrue(torch.equal(outputs[0][:, 0], torch.tensor([1, 3])))
        self.assertTrue(torch.equal(outputs[1][:, 0], torch.tensor([4])))
        self.assertTrue(torch.equal(outputs[2][:, 0], torch.tensor([6, 8])))

    def test_padded_capability_rejects_code_lengths_beyond_stream(self):
        tokenizer = _PaddedTokenizer(invalid_lengths=True)
        batch = _batch(
            _sample(torch.tensor([1.0, 2.0, 3.0]), 16_000),
            _sample(torch.tensor([4.0, 5.0]), 16_000),
        )

        with self.assertRaisesRegex(ValueError, "exceed the code stream extent"):
            AudioTokenizerProvider(tokenizer, AudioView.STABLE).call_batch(batch)

    def test_padded_capability_trims_each_stream_independently(self):
        tokenizer = _PaddedSemanticGlobalTokenizer()
        batch = _batch(
            _sample(torch.tensor([1.0, 2.0, 3.0]), 16_000),
            _sample(torch.tensor([4.0, 5.0, 6.0, 7.0]), 16_000),
        )

        outputs = AudioTokenizerProvider(tokenizer, AudioView.BICODEC).call_batch(batch)

        self.assertEqual(tokenizer.padded_calls, 1)
        self.assertEqual(tuple(outputs[0]["semantic"].shape), (2, 1))
        self.assertEqual(tuple(outputs[0]["global"].shape), (3, 1))
        self.assertEqual(tuple(outputs[1]["semantic"].shape), (4, 1))
        self.assertEqual(tuple(outputs[1]["global"].shape), (3, 1))

    def test_padded_capability_rejects_wrong_fixed_unit_lengths(self):
        tokenizer = _PaddedSemanticGlobalTokenizer(invalid_fixed_lengths=True)
        batch = _batch(
            _sample(torch.tensor([1.0, 2.0, 3.0]), 16_000),
            _sample(torch.tensor([4.0, 5.0, 6.0, 7.0]), 16_000),
        )

        with self.assertRaisesRegex(ValueError, "fixed_units=3"):
            AudioTokenizerProvider(tokenizer, AudioView.BICODEC).call_batch(batch)

    def test_provider_rejects_unsigned_streams(self):
        tokenizer = _Tokenizer(
            AudioCodeSpec(
                sample_rate=16_000,
                streams=(AudioCodeStreamSpec("rvq_0", 16, frame_rate=50.0),),
            ),
            lambda audio, _rate: {
                "rvq_0": torch.zeros((audio.size(0), 1), dtype=torch.uint8)
            },
        )
        with self.assertRaisesRegex(TypeError, "signed integer ids"):
            AudioTokenizerProvider(tokenizer, AudioView.STABLE)(
                {AudioView.WAVEFORM: (torch.zeros(2), 16_000)}
            )


class StructuredAudioCollateTest(unittest.TestCase):
    def test_frame_aligned_mapping_uses_one_shared_temporal_mask(self):
        samples = (
            _token_sample(
                AudioView.LONGCAT,
                {
                    "semantic": torch.tensor([[1], [2]]),
                    "acoustic": torch.tensor([[3, 4], [5, 6]]),
                },
            ),
            _token_sample(
                AudioView.LONGCAT,
                {"semantic": torch.tensor([[7]]), "acoustic": torch.tensor([[8, 9]])},
            ),
        )
        batch = collate_fn(
            {_AUDIO_REF: AudioReq(views=frozenset({AudioView.LONGCAT}))}
        )(samples)
        values = batch.sample[_AUDIO_REF].views[AudioView.LONGCAT]
        self.assertEqual(tuple(values["semantic"].shape), (2, 2, 1))
        self.assertEqual(tuple(values["acoustic"].shape), (2, 2, 2))
        self.assertTrue(
            torch.equal(
                batch.masks[FieldRef(_AUDIO_REF, FieldGroup.VIEWS, AudioView.LONGCAT)],
                torch.tensor([[True, True], [True, False]]),
            )
        )


def _sample(waveform: torch.Tensor, sample_rate: int) -> dict[Any, Any]:
    return {_AUDIO_REF: AudioItem(views={AudioView.WAVEFORM: (waveform, sample_rate)})}


def _batch(*samples: dict[Any, Any]):
    return collate_fn({_AUDIO_REF: AudioReq(views=frozenset({AudioView.WAVEFORM}))})(
        samples
    )


def _token_sample(view: AudioView, value: object) -> dict[Any, Any]:
    return {_AUDIO_REF: AudioItem(views={view: value})}


if __name__ == "__main__":
    unittest.main()
