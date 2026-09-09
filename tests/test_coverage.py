from __future__ import annotations

from array import array
import threading
import unittest

from anydataset.dataset.coverage import (
    CoverageAbortedError,
    CoverageCoordinator,
)
from anydataset._runtime.resume import CompactIndexes
from anydataset._runtime.resume import ComplementIndexes, missing_indexes


class CoverageCoordinatorTest(unittest.TestCase):
    def test_compact_completed_indexes_remain_packed(self):
        expected = 100_000
        packed = CompactIndexes(expected, array("q", range(expected)))

        coordinator = CoverageCoordinator(expected, completed=packed)

        self.assertTrue(coordinator.complete)
        self.assertEqual(coordinator.completed_count, expected)
        self.assertIs(coordinator._completed._compact, packed)
        self.assertEqual(coordinator._completed._values, set())
        self.assertFalse(coordinator.claim(expected - 1).owner)

    def test_compact_completion_keeps_only_new_delta_in_set(self):
        packed = CompactIndexes(3, array("q", (0, 2)))
        coordinator = CoverageCoordinator(3, completed=packed)

        lease = coordinator.claim(1)
        self.assertTrue(lease.owner)
        lease.complete(None)

        self.assertTrue(coordinator.complete)
        self.assertEqual(coordinator._completed._values, {1})
        self.assertIs(coordinator._completed._compact, packed)

    def test_compact_fixed_prefix_does_not_expand_prefix(self):
        packed = CompactIndexes.with_prefix(10, 6, (8,))

        self.assertEqual(len(packed), 7)
        self.assertEqual(packed.prefix_stop, 6)
        self.assertEqual(packed[:3], (0, 1, 2))
        self.assertEqual(packed[-2:], (5, 8))
        self.assertEqual(tuple(missing_indexes(packed, 10)), (6, 7, 9))
        self.assertEqual(tuple(ComplementIndexes(10, packed)), (6, 7, 9))
        self.assertEqual(ComplementIndexes(10, packed)[-1], 9)

    def test_complement_validates_compact_suffix(self):
        with self.assertRaisesRegex(ValueError, "strictly increasing"):
            ComplementIndexes(3, CompactIndexes(3, array("q", (2, 1))))
        with self.assertRaisesRegex(ValueError, "outside expected range"):
            ComplementIndexes(3, CompactIndexes(3, array("q", (3,))))

    def test_compact_completion_validates_universe_shape_without_expanding(self):
        with self.assertRaisesRegex(ValueError, "expected sample count"):
            CoverageCoordinator(
                3,
                completed=CompactIndexes(4, array("q", (0, 1))),
            )

        with self.assertRaisesRegex(ValueError, "more entries"):
            CoverageCoordinator(
                2,
                completed=CompactIndexes(2, array("q", (0, 1, 2))),
            )

        with self.assertRaisesRegex(ValueError, "sorted"):
            CoverageCoordinator(
                3,
                completed=CompactIndexes(3, array("q", (2, 1))),
            )

    def test_initial_completion_and_validation(self):
        coordinator = CoverageCoordinator(3, completed=(0, 2))

        self.assertEqual(coordinator.expected, 3)
        self.assertEqual(coordinator.completed_count, 2)
        self.assertFalse(coordinator.complete)
        self.assertFalse(coordinator.claim(0).owner)
        self.assertIsNone(coordinator.claim(0).wait())

        with self.assertRaises(ValueError):
            CoverageCoordinator(-1)
        with self.assertRaises(IndexError):
            CoverageCoordinator(2, completed=(2,))
        with self.assertRaises(IndexError):
            coordinator.claim(-1)
        with self.assertRaises(TypeError):
            coordinator.claim(True)
        with self.assertRaises(TypeError):
            coordinator.claim(1, require_value=1)  # type: ignore[arg-type]

    def test_same_index_waiter_receives_owner_value(self):
        coordinator = CoverageCoordinator(1)
        owner = coordinator.claim(0, require_value=True)
        waiter = coordinator.claim(0, require_value=True)
        value = object()

        self.assertTrue(owner.owner)
        self.assertFalse(waiter.owner)
        owner.complete(value)

        self.assertIs(owner.wait(), value)
        self.assertIs(waiter.wait(), value)
        self.assertIs(waiter.wait(), value)
        self.assertTrue(coordinator.complete)

    def test_completed_index_recomputes_only_when_value_is_required(self):
        coordinator = CoverageCoordinator(1, completed=(0,))

        covered = coordinator.claim(0)
        recompute = coordinator.claim(0, require_value=True)
        waiter = coordinator.claim(0, require_value=True)

        self.assertFalse(covered.owner)
        self.assertTrue(recompute.owner)
        self.assertFalse(waiter.owner)
        recompute.complete("fresh")
        self.assertEqual(waiter.wait(), "fresh")

        next_recompute = coordinator.claim(0, require_value=True)
        self.assertTrue(next_recompute.owner)
        next_recompute.complete("newer")

    def test_value_is_retained_only_for_active_value_waiters(self):
        coordinator = CoverageCoordinator(1)
        owner = coordinator.claim(0)
        first = coordinator.claim(0, require_value=True)
        second = coordinator.claim(0, require_value=True)
        owner.complete([1, 2, 3])

        self.assertEqual(first.wait(), [1, 2, 3])
        late = coordinator.claim(0, require_value=True)
        self.assertFalse(late.owner)
        self.assertEqual(second.wait(), [1, 2, 3])
        self.assertEqual(late.wait(), [1, 2, 3])

        recompute = coordinator.claim(0, require_value=True)
        self.assertTrue(recompute.owner)
        recompute.complete(None)

    def test_failure_is_global_and_sticky(self):
        coordinator = CoverageCoordinator(2)
        owner = coordinator.claim(0)
        waiter = coordinator.claim(0, require_value=True)
        failure = RuntimeError("provider failed")

        owner.fail(failure)

        for action in (
            waiter.wait,
            lambda: coordinator.claim(1),
            coordinator.wait_complete,
            coordinator.close,
        ):
            with self.assertRaises(RuntimeError) as raised:
                action()
            self.assertIs(raised.exception, failure)

    def test_full_sweep_skips_completed_and_inflight_indexes(self):
        coordinator = CoverageCoordinator(5, completed=(0, 4))
        foreground = coordinator.claim(2)

        sweep = list(coordinator.full_sweep())

        self.assertEqual([lease.index for lease in sweep], [1, 3])
        self.assertTrue(all(lease.owner for lease in sweep))
        foreground.complete(None)
        for lease in sweep:
            lease.complete(None)
        coordinator.wait_complete()
        self.assertEqual(coordinator.completed_count, 5)

    def test_wait_complete_does_not_close_coordinator(self):
        coordinator = CoverageCoordinator(2)
        first = coordinator.claim(0)
        second = coordinator.claim(1)
        returned = threading.Event()

        thread = threading.Thread(
            target=lambda: (coordinator.wait_complete(), returned.set())
        )
        thread.start()
        self.assertFalse(returned.wait(timeout=0.05))
        first.complete(None)
        self.assertFalse(returned.wait(timeout=0.05))
        second.complete(None)
        self.assertTrue(returned.wait(timeout=5))
        thread.join(timeout=5)

        recompute = coordinator.claim(0, require_value=True)
        self.assertTrue(recompute.owner)
        recompute.complete("value")

    def test_close_blocks_claims_and_waits_for_current_owner(self):
        coordinator = CoverageCoordinator(1)
        owner = coordinator.claim(0)
        returned = threading.Event()
        thread = threading.Thread(target=lambda: (coordinator.close(), returned.set()))
        thread.start()

        self.assertFalse(returned.wait(timeout=0.05))
        with self.assertRaisesRegex(RuntimeError, "closed"):
            coordinator.claim(0)
        owner.complete(None)
        self.assertTrue(returned.wait(timeout=5))
        thread.join(timeout=5)

    def test_abort_wakes_waiters_and_invalidates_owner(self):
        coordinator = CoverageCoordinator(1)
        owner = coordinator.claim(0)
        waiter = coordinator.claim(0, require_value=True)
        returned = threading.Event()
        errors = []

        def wait() -> None:
            try:
                waiter.wait()
            except BaseException as error:
                errors.append(error)
            finally:
                returned.set()

        thread = threading.Thread(target=wait)
        thread.start()
        coordinator.abort()

        self.assertTrue(returned.wait(timeout=5))
        thread.join(timeout=5)
        self.assertEqual(len(errors), 1)
        self.assertIsInstance(errors[0], CoverageAbortedError)
        with self.assertRaises(CoverageAbortedError):
            coordinator.claim(0)
        with self.assertRaisesRegex(RuntimeError, "no longer active"):
            owner.complete(None)

    def test_batch_claim_preserves_order_and_reports_owners(self):
        coordinator = CoverageCoordinator(3, completed=(0,))
        batch = coordinator.claim_batch((0, 1, 1, 2))

        self.assertEqual([lease.index for lease in batch], [0, 1, 1, 2])
        self.assertEqual([lease.index for lease in batch.owners], [1, 2])
        for owner in batch.owners:
            owner.complete(None)
        self.assertEqual(batch.wait(), (None, None, None, None))
        coordinator.wait_complete()


if __name__ == "__main__":
    unittest.main()
