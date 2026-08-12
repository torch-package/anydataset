from __future__ import annotations

import unittest
from collections.abc import Sequence
from dataclasses import replace
from io import BytesIO
from typing import Any, cast
from unittest import mock

import anydataset.dataset.morphology as morphology
import torch
from anydataset.dataset.morphology import (
    AudioBatch,
    SpeechBatch,
    SpeechGridBatch,
    SpeechGridView,
    audio_collate,
    load_audio_file,
    speech_collate,
    speech_grid_collate,
)
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    FileBytes,
    Modality,
    Role,
    Sample,
    TextItem,
    TextView,
)


class MorphologyContractTest(unittest.TestCase):
    def test_audio_batch_validates_padded_tensor_contract(self) -> None:
        waveform = torch.zeros(2, 1, 4)
        AudioBatch(waveform=waveform, lengths=torch.tensor([4, 3]))

        with self.assertRaisesRegex(TypeError, "waveform must be a Tensor"):
            AudioBatch(waveform=[[0.0]], lengths=torch.tensor([1]))
        with self.assertRaisesRegex(ValueError, r"\[batch, channels, time\]"):
            AudioBatch(waveform=torch.zeros(2, 4), lengths=torch.tensor([4, 4]))
        with self.assertRaisesRegex(ValueError, r"lengths must have shape \[batch\]"):
            AudioBatch(waveform=waveform, lengths=torch.tensor([[4, 3]]))
        with self.assertRaisesRegex(TypeError, "dtype torch.int64"):
            AudioBatch(waveform=waveform, lengths=torch.tensor([4.0, 3.0]))
        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            AudioBatch(waveform=waveform, lengths=torch.tensor([4, -1]))
        with self.assertRaisesRegex(ValueError, "must not exceed"):
            AudioBatch(waveform=waveform, lengths=torch.tensor([5, 3]))

    def test_speech_batch_validates_text_and_speaker_axes(self) -> None:
        waveform = torch.zeros(2, 1, 4)
        lengths = torch.tensor([4, 3])
        SpeechBatch(
            waveform=waveform,
            lengths=lengths,
            texts=("hello", "world"),
            speaker_ids=("a", "b"),
        )

        with self.assertRaisesRegex(TypeError, "texts must be a tuple"):
            SpeechBatch(waveform=waveform, lengths=lengths, texts=["hello", "world"])
        with self.assertRaisesRegex(
            ValueError, "texts must have length equal to batch"
        ):
            SpeechBatch(waveform=waveform, lengths=lengths, texts=("hello",))
        with self.assertRaisesRegex(TypeError, "texts entries must be str"):
            SpeechBatch(waveform=waveform, lengths=lengths, texts=("hello", None))
        with self.assertRaisesRegex(ValueError, "speaker_ids must have length"):
            SpeechBatch(
                waveform=waveform,
                lengths=lengths,
                texts=("hello", "world"),
                speaker_ids=("a",),
            )

    def test_audio_collate_pads_waveforms(self) -> None:
        dataset = build_toy_audio_dataset(samples=2, seconds=0.01, sample_rate=16000)
        batch = audio_collate(dataset)
        self.assertEqual(batch.waveform.ndim, 3)
        self.assertEqual(tuple(batch.lengths.shape), (2,))

    def test_audio_collate_passes_file_bytes_to_loader(self) -> None:
        payload = FileBytes(b"encoded", ".flac")
        sample = {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(views={AudioView.FILE: payload})
        }
        seen = []

        def load(source):
            seen.append(source)
            return torch.tensor([[1.0, 2.0]]), 16000

        batch = audio_collate((sample,), audio_loader=load)

        self.assertEqual(seen, [payload])
        self.assertEqual(batch.lengths.tolist(), [2])

    def test_load_audio_file_decodes_file_bytes_in_memory(self) -> None:
        payload = FileBytes(b"encoded", ".flac")
        seen = []

        class FakeTorchAudio:
            @staticmethod
            def load(source):
                seen.append(source)
                self.assertIsInstance(source, BytesIO)
                self.assertEqual(source.getvalue(), b"encoded")
                return torch.tensor([[1.0, 2.0]]), 24000

        with mock.patch.dict("sys.modules", {"torchaudio": FakeTorchAudio()}):
            waveform, sample_rate = load_audio_file(payload)

        self.assertTrue(torch.equal(waveform, torch.tensor([[1.0, 2.0]])))
        self.assertEqual(sample_rate, 24000)
        self.assertTrue(seen[0].closed)

    def test_speech_collate_requires_text_not_speaker(self) -> None:
        dataset = build_toy_speech_dataset(samples=2, seconds=0.01, sample_rate=16000)
        batch = speech_collate(dataset)
        self.assertIsNone(batch.speaker_ids)
        self.assertEqual(len(batch.texts), 2)

    def test_speech_collate_keeps_optional_speaker(self) -> None:
        dataset = build_toy_speech_dataset(
            samples=2,
            seconds=0.01,
            sample_rate=16000,
            include_speaker=True,
        )
        batch = speech_collate(dataset)
        self.assertEqual(batch.speaker_ids, ("toy-speaker-0", "toy-speaker-1"))

    def test_speech_collate_rejects_missing_text(self) -> None:
        sample = {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (torch.zeros(1, 8), 16000)},
                meta={AudioMeta.SPEAKER_ID: "spk"},
            ),
        }
        with self.assertRaises(KeyError):
            speech_collate((sample,))

    def test_speech_grid_preserves_axes(self) -> None:
        view = build_toy_speech_grid()
        self.assertEqual(view.shape, (2, 2))
        full = view.full()
        self.assertEqual(full.shape, (1, 2, 2))
        self.assertEqual(full.waveforms.shape[:3], (1, 2, 2))
        self.assertEqual(full.sample_rate, 16000)
        self.assertEqual(full.speaker_ids, (("speaker-a", "speaker-b"),))
        self.assertEqual(full.texts, (("hello", "world"),))
        self.assertEqual(view.by_speaker("speaker-a").shape, (1, 1, 2))
        self.assertEqual(view.by_text(0).shape, (1, 2, 1))
        self.assertEqual(view.by_text(-1).texts, (("world",),))

    def test_speech_grid_assembles_text_major_cells_as_speaker_first(self) -> None:
        cells = [
            _waveform_cell(torch.tensor([[1.0, 2.0]])),
            _waveform_cell(torch.tensor([[3.0]])),
            _waveform_cell(torch.tensor([[4.0]])),
            _waveform_cell(torch.tensor([[5.0, 6.0]])),
        ]
        view = SpeechGridView(cells, ("a", "b"), ("hello", "world"))

        batch = view.full()

        self.assertTrue(
            torch.equal(
                batch.waveforms,
                torch.tensor(
                    [
                        [
                            [[[1.0, 2.0]], [[4.0, 0.0]]],
                            [[[3.0, 0.0]], [[5.0, 6.0]]],
                        ]
                    ]
                ),
            )
        )
        self.assertTrue(torch.equal(batch.lengths, torch.tensor([[[2, 1], [1, 2]]])))

    def test_speech_grid_uses_explicit_labels_and_audio_reference(self) -> None:
        audio_ref = (Role.TARGET, Modality.AUDIO)
        cells = [
            {
                audio_ref: AudioItem(
                    views={AudioView.WAVEFORM: (torch.ones(1, 2), 16_000)}
                )
            }
        ]

        view = SpeechGridView(
            cells,
            speaker_ids=("speaker",),
            texts=("text",),
            audio_ref=audio_ref,
        )

        self.assertIs(view.cells, cells)
        self.assertEqual(view.audio_ref, audio_ref)
        self.assertEqual(view.full().texts, (("text",),))

    def test_speech_grid_selection_reads_only_requested_cells(self) -> None:
        cells = _TrackingCells(
            [
                _waveform_cell(torch.tensor([[1.0]])),
                _waveform_cell(torch.tensor([[2.0]])),
                _waveform_cell(torch.tensor([[3.0]])),
                _waveform_cell(torch.tensor([[4.0]])),
            ]
        )
        view = SpeechGridView(cells, ("a", "b"), ("x", "y"))

        speaker = view.by_speaker("a")
        cell = view.cell(text=1, speaker="b")

        self.assertEqual(cells.batch_reads, [(0, 2), (3,)])
        self.assertEqual(speaker.speaker_ids, (("a",),))
        self.assertEqual(cell.texts, (("y",),))
        self.assertEqual(len(view.pairs(text=0, speakers=("a", "b"))), 2)

    def test_speech_grid_validates_axes_and_waveform_contract(self) -> None:
        with self.assertRaisesRegex(ValueError, "expected 2"):
            SpeechGridView(
                [_waveform_cell(torch.ones(1, 1))],
                ("a", "b"),
                ("text",),
            )
        with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
            SpeechGridView([], ("a", "a"), ("text",))

        mismatched_rate = SpeechGridView(
            [
                _waveform_cell(torch.ones(1, 1), sample_rate=16_000),
                _waveform_cell(torch.ones(1, 1), sample_rate=24_000),
            ],
            ("a", "b"),
            ("text",),
        )
        with self.assertRaisesRegex(ValueError, "share one sample rate"):
            mismatched_rate.full()

        mismatched_speaker = SpeechGridView(
            [
                _waveform_cell(
                    torch.ones(1, 1),
                    speaker_id="unexpected",
                )
            ],
            ("expected",),
            ("text",),
        )
        with self.assertRaisesRegex(ValueError, "expected 'expected'"):
            mismatched_speaker.full()

    def test_speech_grid_text_index_requires_an_integer(self) -> None:
        view = build_toy_speech_grid()

        for text in (True, 0.0, 1.9, "0"):
            with self.subTest(text=text):
                with self.assertRaisesRegex(TypeError, "text row index"):
                    view.by_text(text)

    def test_speech_grid_view_is_waveform_only(self) -> None:
        view = build_toy_speech_grid()

        with self.assertRaises(TypeError):
            view.full(view=AudioView.LONGCAT)

    def test_test_builders_and_redundant_tags_are_not_public(self) -> None:
        for name in (
            "Morphology",
            "build_toy_audio_dataset",
            "build_toy_speech_dataset",
            "build_toy_speech_grid",
            "speech_grid_batch",
        ):
            with self.subTest(name=name):
                self.assertFalse(hasattr(morphology, name))

    def test_speech_grid_collate_pads_independent_axes(self) -> None:
        left = build_toy_speech_grid(
            texts=("a",),
            speakers=("s0", "s1"),
            seconds=0.01,
        ).full()
        right = build_toy_speech_grid(
            texts=("x", "y", "z"),
            speakers=("s0",),
            seconds=0.02,
        ).full()
        batch = speech_grid_collate((left, right))
        self.assertEqual(batch.sample_rate, 16000)
        self.assertEqual(batch.shape, (2, 2, 3))
        self.assertEqual(batch.speaker_ids, (("s0", "s1"), ("s0",)))
        self.assertEqual(batch.texts, (("a",), ("x", "y", "z")))
        self.assertEqual(int(batch.lengths[0, 1, 0].item()) > 0, True)
        self.assertEqual(int(batch.lengths[0, 0, 1].item()), 0)
        self.assertEqual(int(batch.lengths[1, 1, 0].item()), 0)

    def test_speech_grid_allows_unknown_axis_labels(self) -> None:
        known = build_toy_speech_grid(
            texts=("hello", "world"),
            speakers=("speaker-a", "speaker-b"),
            seconds=0.01,
        ).full()
        unknown = SpeechGridBatch(
            waveforms=known.waveforms,
            lengths=known.lengths,
            sample_rate=known.sample_rate,
            speaker_ids=((None, "speaker-b"),),
            texts=(("hello", None),),
        )
        self.assertEqual(unknown.speaker_ids, ((None, "speaker-b"),))
        self.assertEqual(unknown.texts, (("hello", None),))
        batch = speech_grid_collate((known, unknown))
        self.assertEqual(
            batch.speaker_ids,
            (("speaker-a", "speaker-b"), (None, "speaker-b")),
        )
        self.assertEqual(
            batch.texts,
            (("hello", "world"), ("hello", None)),
        )

    def test_speech_grid_collate_requires_uniform_audio_contract(self) -> None:
        grid = build_toy_speech_grid(seconds=0.01).full()

        with self.assertRaisesRegex(ValueError, "uniform sample_rate"):
            speech_grid_collate((grid, replace(grid, sample_rate=8000)))

        stereo = replace(
            grid,
            waveforms=grid.waveforms.repeat(1, 1, 1, 2, 1),
        )
        with self.assertRaisesRegex(ValueError, "uniform channel counts"):
            speech_grid_collate((grid, stereo))

        float64 = replace(grid, waveforms=grid.waveforms.to(torch.float64))
        with self.assertRaisesRegex(TypeError, "uniform waveform dtypes"):
            speech_grid_collate((grid, float64))

    def test_speech_grid_validates_nested_axes_and_padding(self) -> None:
        waveforms = torch.zeros(1, 2, 2, 1, 4)
        lengths = torch.tensor([[[4, 0], [3, 0]]])
        SpeechGridBatch(
            waveforms=waveforms,
            lengths=lengths,
            sample_rate=16000,
            speaker_ids=(("a", "b"),),
            texts=(("hello",),),
        )

        with self.assertRaisesRegex(TypeError, "sample_rate must be an integer"):
            SpeechGridBatch(
                waveforms=waveforms,
                lengths=lengths,
                sample_rate=True,
                speaker_ids=(("a", "b"),),
                texts=(("hello",),),
            )
        with self.assertRaisesRegex(ValueError, "sample_rate must be positive"):
            SpeechGridBatch(
                waveforms=waveforms,
                lengths=lengths,
                sample_rate=0,
                speaker_ids=(("a", "b"),),
                texts=(("hello",),),
            )

        with self.assertRaisesRegex(TypeError, "speaker_ids must be a tuple"):
            SpeechGridBatch(
                waveforms=waveforms,
                lengths=lengths,
                sample_rate=16000,
                speaker_ids=(["a", "b"],),
                texts=(("hello",),),
            )
        invalid_lengths = lengths.clone()
        invalid_lengths[0, 0, 1] = 1
        with self.assertRaisesRegex(ValueError, "outside its labeled axes"):
            SpeechGridBatch(
                waveforms=waveforms,
                lengths=invalid_lengths,
                sample_rate=16000,
                speaker_ids=(("a", "b"),),
                texts=(("hello",),),
            )


def build_toy_audio_dataset(
    *,
    samples: int,
    seconds: float,
    sample_rate: int,
) -> list[Sample]:
    return _toy_utterances(
        samples=samples,
        seconds=seconds,
        sample_rate=sample_rate,
        speech=False,
        include_speaker=False,
    )


def build_toy_speech_dataset(
    *,
    samples: int,
    seconds: float,
    sample_rate: int,
    include_speaker: bool = False,
) -> list[Sample]:
    return _toy_utterances(
        samples=samples,
        seconds=seconds,
        sample_rate=sample_rate,
        speech=True,
        include_speaker=include_speaker,
    )


def _toy_utterances(
    *,
    samples: int,
    seconds: float,
    sample_rate: int,
    speech: bool,
    include_speaker: bool,
) -> list[Sample]:
    steps = max(1, int(seconds * sample_rate))
    time = torch.linspace(0.0, seconds, steps=steps)
    dataset: list[Sample] = []
    for index in range(samples):
        frequency = 220.0 + 55.0 * (index % 4)
        waveform = torch.sin(2 * torch.pi * frequency * time).unsqueeze(0) * 0.05
        meta = (
            {AudioMeta.SPEAKER_ID: f"toy-speaker-{index % 2}"}
            if include_speaker
            else {}
        )
        sample: dict[Any, Any] = {
            (Role.DEFAULT, Modality.AUDIO): AudioItem(
                views={AudioView.WAVEFORM: (waveform, sample_rate)},
                meta=meta,
            )
        }
        if speech:
            sample[Role.DEFAULT, Modality.TEXT] = TextItem(
                views={TextView.TEXT: f"toy-text-{index}"}
            )
        dataset.append(cast(Sample, sample))
    return dataset


def build_toy_speech_grid(
    *,
    texts: Sequence[str] = ("hello", "world"),
    speakers: Sequence[str] = ("speaker-a", "speaker-b"),
    seconds: float = 0.25,
    sample_rate: int = 16_000,
) -> SpeechGridView:
    steps = max(1, int(seconds * sample_rate))
    time = torch.linspace(0.0, seconds, steps=steps)
    cells: list[Sample] = []
    for text_index, _ in enumerate(texts):
        for speaker_index, speaker in enumerate(speakers):
            frequency = 220.0 + 55.0 * speaker_index + 10.0 * text_index
            waveform = torch.sin(2 * torch.pi * frequency * time).unsqueeze(0) * 0.05
            cells.append(
                {
                    (Role.DEFAULT, Modality.AUDIO): AudioItem(
                        views={AudioView.WAVEFORM: (waveform, sample_rate)},
                        meta={AudioMeta.SPEAKER_ID: speaker},
                    ),
                }
            )
    return SpeechGridView(cells, speakers, texts)


class _TrackingCells:
    def __init__(self, cells: Sequence[Sample]) -> None:
        self.cells = tuple(cells)
        self.batch_reads: list[tuple[int, ...]] = []

    def __len__(self) -> int:
        return len(self.cells)

    def __getitem__(self, index: int) -> Sample:
        return self.cells[index]

    def __getitems__(self, indexes: Sequence[int]) -> list[Sample]:
        positions = tuple(indexes)
        self.batch_reads.append(positions)
        return [self.cells[index] for index in positions]


def _waveform_cell(
    waveform: torch.Tensor,
    *,
    sample_rate: int = 16_000,
    speaker_id: str | None = None,
) -> Sample:
    return {
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (waveform, sample_rate)},
            meta=({AudioMeta.SPEAKER_ID: speaker_id} if speaker_id is not None else {}),
        )
    }


if __name__ == "__main__":
    unittest.main()
