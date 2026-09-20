import pickle
import unittest

import anydataset.dataset.speaker as speaker
from anydataset.dataset import DatasetUniverse, MapStyleABC
from anydataset.dataset.speaker import (
    SpeakerAssignment,
    SpeakerCartesianDataset,
    SpeakerIdDataset,
    speaker_cartesian_indexes,
    speaker_for_index,
)
from anydataset.types import Modality, Role, TextItem, TextMeta, TextView


import numpy as np
from anydataset.dataset.metadata import Column, Field, Metadata

KEY = (Role.DEFAULT, Modality.TEXT, TextView.TEXT, "num_chars")


class _GrowingTextDataset(MapStyleABC):
    def __init__(self, text_ref: tuple[Role, Modality]) -> None:
        self.text_ref = text_ref
        self.sealed = False
        self.closed = False
        self.batch_reads: list[tuple[int, ...]] = []
        self.wait_calls: list[tuple[int, float | None]] = []

    @property
    def metadata(self):
        return Metadata.from_columns(
            (Field(KEY),), {KEY: Column(np.arange(len(self)) + 100)}
        )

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

    def _planning_length(self) -> int:
        return len(self)

    def wait_until(self, count: int, *, timeout: float | None = None) -> None:
        self.wait_calls.append((count, timeout))

    def close(self) -> None:
        self.closed = True


class SpeakerIdDatasetTest(unittest.TestCase):
    def test_grid_intermediate_types_are_removed(self):
        for name in (
            "GroupedSpeakerAudioDataset",
            "SpeakerAudioBlock",
            "SpeakerAudioGrid",
            "SpeakerAudioRow",
            "SpeakerAudioSelection",
        ):
            with self.subTest(name=name):
                self.assertFalse(hasattr(speaker, name))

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
        self.assertEqual(universe.metadata[0][KEY], 100)
        self.assertEqual(universe._planning_length(), 2)
        universe.wait_until(2, timeout=1.0)
        self.assertEqual(source.wait_calls, [(2, 1.0)])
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

    def test_cartesian_index_helper_maps_flat_index(self):
        self.assertEqual(speaker_cartesian_indexes(0, 3), (0, 0))
        self.assertEqual(speaker_cartesian_indexes(2, 3), (0, 2))
        self.assertEqual(speaker_cartesian_indexes(3, 3), (1, 0))


if __name__ == "__main__":
    unittest.main()
