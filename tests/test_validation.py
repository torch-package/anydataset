from __future__ import annotations

import unittest

from anydataset._runtime.devices import resolve_devices
from anydataset._validation import (
    non_negative_float,
    optional_non_negative_float,
    optional_positive_float,
)


class ValidationTest(unittest.TestCase):
    def test_devices_require_non_empty_strings(self):
        with self.assertRaisesRegex(TypeError, "contain strings"):
            resolve_devices(("cpu", 1))
        with self.assertRaisesRegex(ValueError, "empty strings"):
            resolve_devices(("cpu", ""))
        with self.assertRaisesRegex(TypeError, "string or iterable"):
            resolve_devices(1)

    def test_optional_positive_float_rejects_non_finite_values(self):
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    optional_positive_float("timeout", value)

    def test_optional_positive_float_rejects_huge_integers_cleanly(self):
        with self.assertRaisesRegex(ValueError, "must be finite"):
            optional_positive_float("timeout", 10**400)
        with self.assertRaisesRegex(ValueError, "must be positive"):
            optional_positive_float("timeout", -(10**400))

    def test_optional_non_negative_float_rejects_invalid_values(self):
        for value in (float("nan"), float("inf"), float("-inf"), 10**400):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "must be finite"):
                    optional_non_negative_float("timeout", value)
        with self.assertRaisesRegex(ValueError, "must be non-negative"):
            non_negative_float("timeout", -1)
        with self.assertRaisesRegex(TypeError, "must be a number"):
            non_negative_float("timeout", True)


if __name__ == "__main__":
    unittest.main()
