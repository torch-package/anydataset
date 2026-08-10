import pickle
import unittest
from typing import Optional

import torch

from anydataset.dataset import DatasetUniverse, MapStyleABC
from anydataset.dataset.speaker import (
    GroupedSpeakerAudioDataset,
    SpeakerAudioBlock,
    SpeakerAudioGrid,
    SpeakerAudioRow,
    SpeakerAudioSelection,
    SpeakerAssignment,
    SpeakerCartesianDataset,
    SpeakerIdDataset,
    speaker_cartesian_indexes,
    speaker_for_index,
)
from anydataset.types import (
    AudioItem,
    AudioMeta,
    AudioView,
    Modality,
    Role,
    TextItem,
    TextMeta,
    TextView,
)


class _GrowingTextDataset(MapStyleABC):
    def __init__(self, text_ref: tuple[Role, Modality]) -> None:
        self.text_ref = text_ref
        self.sealed = False
        self.closed = False
        self.batch_reads: list[tuple[int, ...]] = []

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int):
        return {
            self.text_ref: TextItem(
                views={TextView.TEXT: f"text-{index}"},
            )
        }

    def __getitems__(self, indexes):
        positions = tuple(indexes)
        self.batch_reads.append(positions)
        return [self[index] for index in positions]

    def sample_id(self, index: int) -> str:
        return f"text-{index}"

    def global_index(self, index: int) -> int:
        return 10 + index

    def close(self) -> None:
        self.closed = True


class SpeakerIdDatasetTest(unittest.TestCase):
    def test_aligned_mode_adds_speaker_view(self):
        text_ref = (Role.DEFAULT, Modality.TEXT)
        dataset = [
            {text_ref: TextItem(views={TextView.TEXT: "hello"})},
            {text_ref: TextItem(views={TextView.TEXT: "world"})},
        ]
        wrapped = SpeakerIdDataset(
            dataset,
            {text_ref: SpeakerAssignment(("Vivian", "Ryan"))},
        )

        first = wrapped[0][text_ref]
        second = wrapped[1][text_ref]

        self.assertIsInstance(first, TextItem)
        self.assertIsInstance(second, TextItem)
        assert isinstance(first, TextItem)
        assert isinstance(second, TextItem)
        self.assertEqual(first.views[TextView.SPEAKERS], "Vivian")
        self.assertEqual(second.views[TextView.SPEAKERS], "Ryan")
        self.assertEqual(first.views[TextView.TEXT], "hello")

    def test_assignments_support_multiple_text_references(self):
        source_ref = (Role.SOURCE, Modality.TEXT)
        target_ref = (Role.TARGET, Modality.TEXT)
        dataset = [
            {
                source_ref: TextItem(views={TextView.TEXT: "你好"}),
                target_ref: TextItem(views={TextView.TEXT: "hello"}),
            },
            {
                source_ref: TextItem(views={TextView.TEXT: "世界"}),
                target_ref: TextItem(views={TextView.TEXT: "world"}),
            },
            {
                source_ref: TextItem(views={TextView.TEXT: "再见"}),
                target_ref: TextItem(views={TextView.TEXT: "goodbye"}),
            },
        ]
        wrapped = SpeakerIdDataset(
            dataset,
            {
                source_ref: SpeakerAssignment(("Vivian", "Ryan", "Aiden")),
                target_ref: SpeakerAssignment(("Ryan", "Vivian"), mode="cycle"),
            },
        )

        first = wrapped[0]
        second = wrapped[1]
        third = wrapped[2]

        self.assertEqual(first[source_ref].views[TextView.SPEAKERS], "Vivian")
        self.assertEqual(first[target_ref].views[TextView.SPEAKERS], "Ryan")
        self.assertEqual(second[source_ref].views[TextView.SPEAKERS], "Ryan")
        self.assertEqual(second[target_ref].views[TextView.SPEAKERS], "Vivian")
        self.assertEqual(third[source_ref].views[TextView.SPEAKERS], "Aiden")
        self.assertEqual(third[target_ref].views[TextView.SPEAKERS], "Ryan")

    def test_cycle_mode_reuses_speaker_ids(self):
        self.assertEqual(speaker_for_index(0, ("Vivian", "Ryan"), "cycle"), "Vivian")
        self.assertEqual(speaker_for_index(1, ("Vivian", "Ryan"), "cycle"), "Ryan")
        self.assertEqual(speaker_for_index(2, ("Vivian", "Ryan"), "cycle"), "Vivian")

    def test_random_mode_is_deterministic_by_index_and_seed(self):
        speakers = ("Vivian", "Ryan", "Aiden")
        first = tuple(
            speaker_for_index(index, speakers, "random", seed=7) for index in range(20)
        )
        repeated = tuple(
            speaker_for_index(index, speakers, "random", seed=7) for index in range(20)
        )
        changed = tuple(
            speaker_for_index(index, speakers, "random", seed=8) for index in range(20)
        )

        self.assertEqual(first, repeated)
        self.assertNotEqual(first, changed)
        self.assertTrue(set(first) <= set(speakers))
        self.assertNotEqual(first, tuple(speakers[index % 3] for index in range(20)))

    def test_random_assignment_reuses_selection_for_duplicate_indexes(self):
        text_ref = (Role.DEFAULT, Modality.TEXT)
        source = _GrowingTextDataset(text_ref)
        wrapped = SpeakerIdDataset(
            source,
            {
                text_ref: SpeakerAssignment(
                    ("Vivian", "Ryan", "Aiden"),
                    mode="random",
                    seed=19,
                )
            },
        )

        values = wrapped.__getitems__((1, 0, 1))
        speakers = [value[text_ref].views[TextView.SPEAKERS] for value in values]

        self.assertEqual(speakers[0], speakers[2])
        self.assertEqual(source.batch_reads, [(1, 0, 1)])

    def test_random_seed_must_be_non_negative_integer(self):
        with self.assertRaisesRegex(TypeError, "seed must be an integer"):
            SpeakerAssignment(("Vivian",), mode="random", seed=True)
        with self.assertRaisesRegex(ValueError, "seed must be non-negative"):
            SpeakerAssignment(("Vivian",), mode="random", seed=-1)

    def test_speaker_for_index_validates_mode_before_empty_speakers(self):
        with self.assertRaisesRegex(ValueError, "mode must be"):
            speaker_for_index(0, (), "invalid")

    def test_aligned_mode_requires_matching_lengths(self):
        text_ref = (Role.DEFAULT, Modality.TEXT)
        dataset = [{text_ref: TextItem(views={TextView.TEXT: "hello"})}]

        with self.assertRaisesRegex(ValueError, "match dataset length"):
            SpeakerIdDataset(
                dataset,
                {text_ref: SpeakerAssignment(("Vivian", "Ryan"))},
            )

    def test_assignments_must_not_be_empty(self):
        with self.assertRaisesRegex(ValueError, "non-empty mapping"):
            SpeakerIdDataset([], {})

    def test_cycle_speaker_ids_must_not_be_empty(self):
        with self.assertRaisesRegex(ValueError, "must not be empty"):
            SpeakerAssignment((), mode="cycle")

    def test_empty_aligned_assignment_supports_empty_dataset(self):
        wrapped = SpeakerIdDataset(
            [],
            {(Role.DEFAULT, Modality.TEXT): SpeakerAssignment(())},
        )

        self.assertEqual(len(wrapped), 0)

    def test_existing_speaker_must_match_assignment(self):
        text_ref = (Role.DEFAULT, Modality.TEXT)
        dataset = [
            {
                text_ref: TextItem(
                    views={
                        TextView.TEXT: "hello",
                        TextView.SPEAKERS: "Vivian",
                    }
                )
            }
        ]
        wrapped = SpeakerIdDataset(
            dataset,
            {text_ref: SpeakerAssignment(("Ryan",))},
        )

        with self.assertRaisesRegex(ValueError, "already has speaker id 'Vivian'"):
            _ = wrapped[0]

    def test_assignment_wrapper_is_picklable(self):
        text_ref = (Role.DEFAULT, Modality.TEXT)
        wrapped = SpeakerIdDataset(
            [{text_ref: TextItem(views={TextView.TEXT: "hello"})}],
            {text_ref: SpeakerAssignment(("Vivian",))},
        )

        restored = pickle.loads(pickle.dumps(wrapped))

        item = restored[0][text_ref]
        assert isinstance(item, TextItem)
        self.assertEqual(item.views[TextView.SPEAKERS], "Vivian")

    def test_assignment_wrapper_preserves_growing_lifecycle(self):
        text_ref = (Role.DEFAULT, Modality.TEXT)
        source = _GrowingTextDataset(text_ref)
        wrapped = SpeakerIdDataset(
            source,
            {text_ref: SpeakerAssignment(("Vivian",), mode="cycle")},
        )
        universe = DatasetUniverse(
            wrapped,
            sample_identity=source,
            index_identity=source,
        )

        self.assertIsInstance(wrapped, MapStyleABC)
        self.assertFalse(wrapped.sealed)
        self.assertEqual(universe.sample_id(0), "text-0")
        self.assertEqual(universe.global_index(0), 10)
        source.sealed = True
        self.assertTrue(wrapped.sealed)

        universe.close()
        self.assertTrue(source.closed)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            len(wrapped)

    def test_assignment_wrapper_preserves_batch_order_and_duplicates(self):
        text_ref = (Role.DEFAULT, Modality.TEXT)
        source = _GrowingTextDataset(text_ref)
        wrapped = SpeakerIdDataset(
            source,
            {text_ref: SpeakerAssignment(("Vivian", "Ryan"), mode="cycle")},
        )

        values = wrapped.__getitems__((1, 0, 1))

        self.assertEqual(
            [value[text_ref].views[TextView.SPEAKERS] for value in values],
            ["Ryan", "Vivian", "Ryan"],
        )
        self.assertEqual(source.batch_reads, [(1, 0, 1)])

    def test_cartesian_dataset_repeats_each_text_for_all_speakers(self):
        dataset = [
            {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "hello"})},
            {(Role.DEFAULT, Modality.TEXT): TextItem(views={TextView.TEXT: "world"})},
        ]

        wrapped = SpeakerCartesianDataset(dataset, ("Vivian", "Ryan"))

        self.assertEqual(len(wrapped), 4)
        first = wrapped[0][Role.DEFAULT, Modality.TEXT]
        second = wrapped[1][Role.DEFAULT, Modality.TEXT]
        third = wrapped[2][Role.DEFAULT, Modality.TEXT]
        assert isinstance(first, TextItem)
        assert isinstance(second, TextItem)
        assert isinstance(third, TextItem)
        self.assertEqual(first.views[TextView.TEXT], "hello")
        self.assertEqual(first.views[TextView.SPEAKERS], "Vivian")
        self.assertEqual(first.meta[TextMeta.SOURCE_INDEX], 0)
        self.assertEqual(second.views[TextView.SPEAKERS], "Ryan")
        self.assertEqual(second.meta[TextMeta.SOURCE_INDEX], 0)
        self.assertEqual(third.views[TextView.TEXT], "world")
        self.assertEqual(third.meta[TextMeta.SOURCE_INDEX], 1)

    def test_grouped_audio_restores_text_axis(self):
        dataset = [
            _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0, 2.0]])),
            _flat_sample("hello", "Ryan", 0, torch.tensor([[3.0]])),
            _flat_sample("world", "Vivian", 1, torch.tensor([[4.0]])),
            _flat_sample("world", "Ryan", 1, torch.tensor([[5.0, 6.0]])),
        ]

        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian", "Ryan"))
        sample = grouped[0]
        text = sample[Role.DEFAULT, Modality.TEXT]
        audio = sample[Role.DEFAULT, Modality.AUDIO]
        assert isinstance(text, TextItem)
        assert isinstance(audio, AudioItem)

        self.assertEqual(len(grouped), 2)
        self.assertEqual(text.views, {TextView.TEXT: "hello"})
        self.assertEqual(text.meta[TextMeta.SOURCE_INDEX], 0)
        self.assertEqual(audio.views[AudioView.SPEAKERS], ("Vivian", "Ryan"))
        self.assertTrue(
            torch.equal(audio.views[AudioView.SPEAKER_LENGTHS], torch.tensor([2, 1]))
        )
        waveform, sample_rate = audio.views[AudioView.WAVEFORM]
        self.assertEqual(sample_rate, 24_000)
        self.assertTrue(
            torch.equal(waveform, torch.tensor([[[1.0, 2.0]], [[3.0, 0.0]]]))
        )
        self.assertNotIn(AudioMeta.SPEAKER_ID, audio.meta)
        second_text = grouped[1][Role.DEFAULT, Modality.TEXT]
        assert isinstance(second_text, TextItem)
        self.assertEqual(second_text.views[TextView.TEXT], "world")

    def test_grouped_audio_requires_complete_speaker_groups(self):
        dataset = [
            _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0]])),
        ]

        with self.assertRaisesRegex(ValueError, "divisible by speaker count"):
            GroupedSpeakerAudioDataset(dataset, ("Vivian", "Ryan"))

    def test_grouped_audio_rejects_mismatched_text_content(self):
        dataset = [
            _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0]])),
            _flat_sample("different", "Ryan", 0, torch.tensor([[2.0]])),
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian", "Ryan"))

        with self.assertRaisesRegex(ValueError, "text content differs"):
            _ = grouped[0]

    def test_grouped_audio_rejects_mismatched_source_index(self):
        dataset = [
            _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0]])),
            _flat_sample("hello", "Ryan", 1, torch.tensor([[2.0]])),
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian", "Ryan"))

        with self.assertRaisesRegex(ValueError, "expected 0"):
            _ = grouped[0]

    def test_grouped_audio_rejects_mismatched_speaker_order(self):
        dataset = [
            _flat_sample("hello", "Ryan", 0, torch.tensor([[1.0]])),
            _flat_sample("hello", "Vivian", 0, torch.tensor([[2.0]])),
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian", "Ryan"))

        with self.assertRaisesRegex(ValueError, "expected 'Vivian'"):
            _ = grouped[0]

    def test_grouped_audio_rejects_mismatched_audio_speaker(self):
        dataset = [
            _flat_sample(
                "hello",
                "Vivian",
                0,
                torch.tensor([[1.0]]),
                audio_speaker_id="Ryan",
            )
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian",))

        with self.assertRaisesRegex(ValueError, "audio speaker 'Ryan'"):
            _ = grouped[0]

    def test_grouped_audio_allows_missing_audio_speaker_meta(self):
        dataset = [
            _flat_sample(
                "hello",
                "Vivian",
                0,
                torch.tensor([[1.0]]),
                include_audio_speaker_id=False,
            )
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian",))

        audio = grouped[0][Role.DEFAULT, Modality.AUDIO]

        assert isinstance(audio, AudioItem)
        self.assertEqual(audio.views[AudioView.SPEAKERS], ("Vivian",))

    def test_grouped_audio_rejects_invalid_sample_rate(self):
        dataset = [
            _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0]]), sample_rate=0)
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian",))

        with self.assertRaisesRegex(ValueError, "sample rate must be positive"):
            _ = grouped[0]

    def test_grouped_audio_rejects_mismatched_sample_rates(self):
        dataset = [
            _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0]])),
            _flat_sample(
                "hello",
                "Ryan",
                0,
                torch.tensor([[2.0]]),
                sample_rate=16_000,
            ),
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian", "Ryan"))

        with self.assertRaisesRegex(ValueError, "share one sample rate"):
            _ = grouped[0]

    def test_grouped_audio_rejects_non_2d_waveform(self):
        dataset = [_flat_sample("hello", "Vivian", 0, torch.tensor([1.0, 2.0]))]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian",))

        with self.assertRaisesRegex(ValueError, r"shape \[channel, time\]"):
            _ = grouped[0]

    def test_grouped_audio_rejects_mismatched_channels(self):
        dataset = [
            _flat_sample("hello", "Vivian", 0, torch.ones(1, 2)),
            _flat_sample("hello", "Ryan", 0, torch.ones(2, 2)),
        ]
        grouped = GroupedSpeakerAudioDataset(dataset, ("Vivian", "Ryan"))

        with self.assertRaisesRegex(ValueError, "expected prefix shape"):
            _ = grouped[0]

    def test_cartesian_index_helper_maps_flat_index(self):
        self.assertEqual(speaker_cartesian_indexes(0, 3), (0, 0))
        self.assertEqual(speaker_cartesian_indexes(2, 3), (0, 2))
        self.assertEqual(speaker_cartesian_indexes(3, 3), (1, 0))


class SpeakerAudioGridTest(unittest.TestCase):
    def test_exposes_cells_rows_and_shape(self):
        cells = _speaker_grid_cells()

        grid = SpeakerAudioGrid(cells, ("Vivian", "Ryan"))

        self.assertEqual(grid.shape, (2, 1, 2))
        self.assertEqual(len(grid), 2)
        self.assertIs(grid.cells, cells)
        self.assertIs(grid.dataset, cells)
        self.assertIsInstance(grid.rows, GroupedSpeakerAudioDataset)
        first_block = grid[0]
        self.assertEqual(first_block.shape, (1, 2))
        self.assertEqual(first_block.texts, ("hello",))

    def test_selects_and_loads_one_text_row(self):
        grid = SpeakerAudioGrid(_speaker_grid_cells(), ("Vivian", "Ryan"))

        selection = grid.select(source=0, text=0)
        block = selection.load()

        self.assertIsInstance(selection, SpeakerAudioSelection)
        self.assertIsInstance(block, SpeakerAudioBlock)
        self.assertEqual(selection.shape, (1, 2))
        self.assertEqual(block.shape, (1, 2))
        self.assertEqual(block.text_indices, (0,))
        self.assertEqual(block.source_indices, (0,))
        self.assertEqual(block.roles, (Role.DEFAULT,))
        self.assertEqual(block.texts, ("hello",))
        self.assertEqual(block.speaker_ids, ("Vivian", "Ryan"))
        self.assertEqual(block.sample_rate, 24_000)
        self.assertTrue(torch.equal(block.lengths, torch.tensor([[2, 1]])))
        self.assertTrue(
            torch.equal(
                block.waveforms,
                torch.tensor([[[[1.0, 2.0]], [[3.0, 0.0]]]]),
            )
        )

    def test_selects_and_loads_one_speaker_column(self):
        grid = SpeakerAudioGrid(_speaker_grid_cells(), ("Vivian", "Ryan"))

        block = grid.select(speaker="Vivian").load()

        self.assertEqual(block.shape, (2, 1))
        self.assertEqual(block.text_indices, (0, 1))
        self.assertEqual(block.source_indices, (0, 1))
        self.assertEqual(block.roles, (Role.DEFAULT, Role.DEFAULT))
        self.assertEqual(block.texts, ("hello", "world"))
        self.assertEqual(block.speaker_ids, ("Vivian",))
        self.assertTrue(torch.equal(block.lengths, torch.tensor([[2], [1]])))
        self.assertTrue(
            torch.equal(
                block.waveforms,
                torch.tensor([[[[1.0, 2.0]]], [[[4.0, 0.0]]]]),
            )
        )

    def test_selects_and_loads_full_grid(self):
        grid = SpeakerAudioGrid(_speaker_grid_cells(), ("Vivian", "Ryan"))

        block = grid.select().load()

        self.assertEqual(block.shape, (2, 2))
        self.assertTrue(torch.equal(block.lengths, torch.tensor([[2, 1], [1, 2]])))
        self.assertTrue(
            torch.equal(
                block.waveforms,
                torch.tensor(
                    [
                        [[[1.0, 2.0]], [[3.0, 0.0]]],
                        [[[4.0, 0.0]], [[5.0, 6.0]]],
                    ]
                ),
            )
        )

    def test_codec_view_uses_the_same_grid_selection(self):
        cells = [
            _flat_view_sample(
                "hello",
                "Vivian",
                0,
                AudioView.LONGCAT,
                torch.tensor([[1, 2], [3, 4]]),
            ),
            _flat_view_sample(
                "hello",
                "Ryan",
                0,
                AudioView.LONGCAT,
                torch.tensor([[5, 6]]),
            ),
            _flat_view_sample(
                "world",
                "Vivian",
                1,
                AudioView.LONGCAT,
                torch.tensor([[7, 8]]),
            ),
            _flat_view_sample(
                "world",
                "Ryan",
                1,
                AudioView.LONGCAT,
                torch.tensor([[9, 10], [11, 12]]),
            ),
        ]
        grid = SpeakerAudioGrid(
            cells,
            ("Vivian", "Ryan"),
        )

        block = grid.select(speaker="Vivian").load(view=AudioView.LONGCAT)
        first_row = grid.rows.load(0, view=AudioView.LONGCAT)[
            Role.DEFAULT, Modality.AUDIO
        ]

        assert isinstance(first_row, AudioItem)
        self.assertEqual(block.text_indices, (0, 1))
        self.assertEqual(block.speaker_ids, ("Vivian",))
        self.assertIs(block.audio_view, AudioView.LONGCAT)
        self.assertTrue(
            torch.equal(
                block.audio.views[AudioView.LONGCAT],
                torch.tensor([[[[1, 2], [3, 4]]], [[[7, 8], [0, 0]]]]),
            )
        )
        self.assertTrue(torch.equal(block.lengths, torch.tensor([[2], [1]])))
        self.assertEqual(
            tuple(first_row.views[AudioView.LONGCAT].shape),
            (2, 2, 2),
        )

    def test_bicodec_view_preserves_separate_unit_axes(self):
        cells = [
            _flat_view_sample(
                "hello",
                "Vivian",
                0,
                AudioView.BICODEC,
                {
                    "semantic": torch.tensor([[1], [2]]),
                    "global": torch.tensor([[10], [11]]),
                },
            ),
            _flat_view_sample(
                "hello",
                "Ryan",
                0,
                AudioView.BICODEC,
                {
                    "semantic": torch.tensor([[3]]),
                    "global": torch.tensor([[12], [13]]),
                },
            ),
        ]
        grid = SpeakerAudioGrid(
            cells,
            ("Vivian", "Ryan"),
        )

        block = grid.select().load(view=AudioView.BICODEC)
        values = block.audio.views[AudioView.BICODEC]

        self.assertTrue(
            torch.equal(
                values["semantic"],
                torch.tensor([[[[1], [2]], [[3], [0]]]]),
            )
        )
        self.assertTrue(
            torch.equal(
                values["global"],
                torch.tensor([[[[10], [11]], [[12], [13]]]]),
            )
        )
        self.assertTrue(torch.equal(block.lengths, torch.tensor([[2, 1]])))

    def test_bicodec_view_rejects_legacy_acoustic_key(self):
        cells = [
            _flat_view_sample(
                "hello",
                "Vivian",
                0,
                AudioView.BICODEC,
                {
                    "semantic": torch.tensor([[1]]),
                    "acoustic": torch.tensor([[10]]),
                },
            )
        ]
        grid = SpeakerAudioGrid(cells, ("Vivian",))

        with self.assertRaisesRegex(ValueError, "semantic.*global"):
            grid.select().load(view=AudioView.BICODEC)

    def test_multiple_views_require_explicit_selection(self):
        cells = _speaker_grid_cells()
        for index, sample in enumerate(cells):
            audio = sample[Role.DEFAULT, Modality.AUDIO]
            assert isinstance(audio, AudioItem)
            sample[Role.DEFAULT, Modality.AUDIO] = AudioItem(
                views={
                    **audio.views,
                    AudioView.LONGCAT: torch.tensor([[index + 1, index + 2]]),
                },
                meta=audio.meta,
            )
        grid = SpeakerAudioGrid(cells, ("Vivian", "Ryan"))

        with self.assertRaisesRegex(ValueError, "multiple audio views"):
            grid.select().load()

        block = grid.select().load(view=AudioView.LONGCAT)
        self.assertIs(block.audio_view, AudioView.LONGCAT)

    def test_selects_and_loads_one_cell_without_squeezing_axes(self):
        grid = SpeakerAudioGrid(_speaker_grid_cells(), ("Vivian", "Ryan"))

        block = grid.select(source=1, text=0, speaker="Ryan").load()

        self.assertEqual(block.shape, (1, 1))
        self.assertEqual(block.text_indices, (1,))
        self.assertEqual(block.texts, ("world",))
        self.assertEqual(block.speaker_ids, ("Ryan",))
        self.assertEqual(tuple(block.waveforms.shape), (1, 1, 1, 2))
        self.assertTrue(torch.equal(block.lengths, torch.tensor([[2]])))

    def test_column_load_reads_only_selected_speaker_cells(self):
        cells = _speaker_grid_cells()
        cells[1] = _flat_sample(
            "hello",
            "wrong",
            0,
            torch.tensor([[3.0]]),
        )
        grid = SpeakerAudioGrid(cells, ("Vivian", "Ryan"))

        block = grid.select(speaker="Vivian").load()

        self.assertEqual(block.shape, (2, 1))

    def test_preserves_repeated_source_indices_and_roles(self):
        cells = [
            _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0, 2.0]])),
            _flat_sample("hello", "Ryan", 0, torch.tensor([[3.0]])),
            _flat_sample("你好", "Vivian", 0, torch.tensor([[4.0]])),
            _flat_sample("你好", "Ryan", 0, torch.tensor([[5.0, 6.0]])),
        ]
        grid = SpeakerAudioGrid(
            cells,
            ("Vivian", "Ryan"),
            row_specs=(
                SpeakerAudioRow(source_index=0, role=Role.SOURCE),
                SpeakerAudioRow(source_index=0, role=Role.TARGET),
            ),
        )

        block = grid.select(speaker="Vivian").load()
        source_block = grid[0]

        self.assertEqual(grid.shape, (1, 2, 2))
        self.assertEqual(grid.source_indices, (0,))
        self.assertEqual(grid.text_roles, (Role.SOURCE, Role.TARGET))
        self.assertEqual(block.text_indices, (0, 1))
        self.assertEqual(block.source_indices, (0, 0))
        self.assertEqual(block.roles, (Role.SOURCE, Role.TARGET))
        self.assertEqual(block.texts, ("hello", "你好"))
        self.assertEqual(source_block.shape, (2, 2))
        self.assertEqual(source_block.roles, (Role.SOURCE, Role.TARGET))

    def test_rejects_invalid_grid_selection(self):
        grid = SpeakerAudioGrid(_speaker_grid_cells(), ("Vivian", "Ryan"))

        with self.assertRaisesRegex(IndexError, "text position is out of range"):
            grid.select(text=2)
        with self.assertRaisesRegex(ValueError, "not present in the grid"):
            grid.select(speaker="Aiden")
        with self.assertRaisesRegex(ValueError, "must not contain duplicates"):
            SpeakerAudioGrid(_speaker_grid_cells(), ("Vivian", "Vivian"))
        with self.assertRaisesRegex(ValueError, "row_specs contains 1 rows"):
            SpeakerAudioGrid(
                _speaker_grid_cells(),
                ("Vivian", "Ryan"),
                row_specs=(SpeakerAudioRow(source_index=0, role=Role.DEFAULT),),
            )


def _speaker_grid_cells():
    return [
        _flat_sample("hello", "Vivian", 0, torch.tensor([[1.0, 2.0]])),
        _flat_sample("hello", "Ryan", 0, torch.tensor([[3.0]])),
        _flat_sample("world", "Vivian", 1, torch.tensor([[4.0]])),
        _flat_sample("world", "Ryan", 1, torch.tensor([[5.0, 6.0]])),
    ]


def _flat_view_sample(text, speaker, source_index, view, value):
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text, TextView.SPEAKERS: speaker},
            meta={TextMeta.SOURCE_INDEX: source_index},
        ),
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={view: value},
            meta={AudioMeta.SPEAKER_ID: speaker},
        ),
    }


def _flat_sample(
    text: str,
    speaker_id: str,
    source_index: int,
    waveform: torch.Tensor,
    *,
    sample_rate: int = 24_000,
    audio_speaker_id: Optional[str] = None,
    include_audio_speaker_id: bool = True,
):
    audio_meta = (
        {
            AudioMeta.SPEAKER_ID: speaker_id
            if audio_speaker_id is None
            else audio_speaker_id
        }
        if include_audio_speaker_id
        else {}
    )
    return {
        (Role.DEFAULT, Modality.TEXT): TextItem(
            views={TextView.TEXT: text, TextView.SPEAKERS: speaker_id},
            meta={TextMeta.SOURCE_INDEX: source_index},
        ),
        (Role.DEFAULT, Modality.AUDIO): AudioItem(
            views={AudioView.WAVEFORM: (waveform, sample_rate)},
            meta=audio_meta,
        ),
    }


if __name__ == "__main__":
    unittest.main()
