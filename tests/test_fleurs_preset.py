from __future__ import annotations

import unittest
from typing import Any

from anydataset import Lang, Preset
from anydataset.presets.fleurs import Fleurs
from anydataset.types import Modality, Role, TextItem, TextMeta


class FleursPresetTest(unittest.TestCase):
    def test_default_locale_drives_spec_and_sample_language(self):
        dataset = _dataset()

        self.assertEqual(dataset.spec.load_options["config_name"], "en_us")
        self.assertEqual(_sample_lang(dataset), Lang.EN)

    def test_explicit_locale_drives_spec_and_sample_language(self):
        dataset = _dataset(locale="fr_fr")
        spec = Preset.FLEURS.spec(locale="fr_fr")

        self.assertEqual(dataset.spec.load_options["config_name"], "fr_fr")
        self.assertEqual(spec.load_options["config_name"], "fr_fr")
        self.assertEqual(_sample_lang(dataset), Lang.FR)

    def test_rejects_invalid_locale_before_prepare(self):
        cases: tuple[tuple[object, type[Exception]], ...] = (
            (None, TypeError),
            (1, TypeError),
            (Lang.EN, TypeError),
            ("", ValueError),
            (" ", ValueError),
            (" en_us", ValueError),
            ("en_us ", ValueError),
        )

        for locale, error in cases:
            with self.subTest(locale=locale, entry="dataset"):
                with self.assertRaisesRegex(error, "FLEURS locale"):
                    Fleurs(locale=locale)  # type: ignore[arg-type]
            with self.subTest(locale=locale, entry="spec"):
                with self.assertRaisesRegex(error, "FLEURS locale"):
                    Preset.FLEURS.spec(locale=locale)

    def test_reserves_physical_config_name(self):
        with self.assertRaisesRegex(ValueError, "reserve config_name"):
            Fleurs(config_name="fr_fr")


def _dataset(**load_options: Any) -> Fleurs:
    dataset = Fleurs(**load_options)
    dataset._dataset = [
        {
            "audio": {
                "array": [0.0],
                "sampling_rate": 16_000,
            },
            "transcription": "bonjour",
        }
    ]
    return dataset


def _sample_lang(dataset: Fleurs) -> Lang:
    text = dataset[0][Role.DEFAULT, Modality.TEXT]
    assert isinstance(text, TextItem)
    return text.meta[TextMeta.LANG]


if __name__ == "__main__":
    unittest.main()
