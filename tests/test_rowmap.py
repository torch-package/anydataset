import unittest

import torch

from anydataset.types import (
    AudioMeta,
    AudioView,
    ImageMeta,
    ImageView,
    Lang,
    Modality,
    Role,
    TextMeta,
    TextView,
)
from anydataset.rowmap import audio_map, image_map, labels, sample_from_row, text_map
from anydataset import remap_lang


class RowMapTest(unittest.TestCase):
    def test_remap_lang_normalizes_dataset_language_labels(self):
        self.assertEqual(remap_lang("en_us"), Lang.EN)
        self.assertEqual(remap_lang("zh-CN"), Lang.ZH)
        self.assertEqual(remap_lang("cmn", {"cmn": Lang.ZH}), Lang.ZH)
        with self.assertRaisesRegex(ValueError, "Unsupported language"):
            remap_lang("klingon")

    def test_sample_from_row_maps_hf_audio_text_and_labels(self):
        row = {
            "audio": {
                "array": [0.1, 0.2],
                "sampling_rate": 16000,
            },
            "transcription": "hello",
            "category": "speech",
            "target": 3,
        }

        sample = sample_from_row(
            row,
            audio={
                "audio": AudioView.WAVEFORM,
                "category": AudioMeta.LABEL,
                "target": labels("target"),
            },
            text={"transcription": TextView.TEXT},
            text_values={TextMeta.LANG: "en"},
        )

        audio = sample[Role.DEFAULT, Modality.AUDIO]
        text = sample[Role.DEFAULT, Modality.TEXT]
        self.assertEqual(audio.views[AudioView.WAVEFORM], ([0.1, 0.2], 16000))
        self.assertEqual(audio.meta[AudioMeta.DURATION], 2 / 16000)
        self.assertEqual(audio.meta[AudioMeta.LABEL], "speech")
        self.assertEqual(audio.meta[AudioMeta.LABELS], {"target": 3})
        self.assertEqual(text.views[TextView.TEXT], "hello")
        self.assertEqual(text.meta[TextMeta.LANG], Lang.EN)

    def test_sample_from_row_maps_image_classification_fields(self):
        sample = sample_from_row(
            {
                "image": [[1, 2], [3, 4]],
                "label": 7,
            },
            image={
                "image": ImageView.PIXEL,
                "label": ImageMeta.LABEL,
            },
        )

        image = sample[Role.DEFAULT, Modality.IMAGE]
        self.assertEqual(image.views[ImageView.PIXEL], [[1, 2], [3, 4]])
        self.assertEqual(image.meta[ImageMeta.LABEL], 7)

    def test_sample_from_row_requires_audio_sample_rate(self):
        with self.assertRaisesRegex(ValueError, "sample_rate"):
            sample_from_row(
                {"audio": [0.1, 0.2]},
                audio={"audio": AudioView.WAVEFORM},
            )

    def test_sample_from_row_rejects_invalid_audio_sample_rate(self):
        cases = (
            (16000.5, TypeError),
            (True, TypeError),
            (0, ValueError),
            (-1, ValueError),
        )

        for sample_rate, error in cases:
            with self.subTest(sample_rate=sample_rate):
                with self.assertRaisesRegex(error, "sampling_rate"):
                    sample_from_row(
                        {
                            "audio": {
                                "array": [0.1, 0.2],
                                "sampling_rate": sample_rate,
                            }
                        },
                        audio={"audio": AudioView.WAVEFORM},
                    )

    def test_waveform_duration_uses_last_tensor_axis(self):
        sample = sample_from_row(
            {
                "audio": {
                    "array": torch.zeros((2, 800)),
                    "sampling_rate": 16_000,
                }
            },
            audio={"audio": AudioView.WAVEFORM},
        )

        audio = sample[Role.DEFAULT, Modality.AUDIO]
        self.assertEqual(audio.meta[AudioMeta.DURATION], 0.05)

    def test_waveform_duration_must_be_positive(self):
        with self.assertRaisesRegex(ValueError, "duration"):
            sample_from_row(
                {
                    "audio": {
                        "array": [],
                        "sampling_rate": 16_000,
                    }
                },
                audio={"audio": AudioView.WAVEFORM},
            )

    def test_sample_from_row_rejects_duplicate_field_targets(self):
        with self.assertRaisesRegex(ValueError, "Duplicate text view target"):
            sample_from_row(
                {"first": "hello", "second": "world"},
                text={
                    "first": TextView.TEXT,
                    "second": TextView.TEXT,
                },
            )
        with self.assertRaisesRegex(ValueError, "Duplicate text metadata target"):
            sample_from_row(
                {"text": "hello", "lang": "fr"},
                text={
                    "text": TextView.TEXT,
                    "lang": TextMeta.LANG,
                },
                text_values={TextMeta.LANG: "en"},
            )

    def test_sample_from_row_maps_wmt19_style_translation_roles(self):
        sample = sample_from_row(
            {
                "translation": {
                    "en": "The tea is hot.",
                    "de": "Der Tee ist heiss.",
                }
            },
            items={
                (Role.SOURCE, Modality.TEXT): text_map(
                    {("translation", "en"): TextView.TEXT},
                    values={TextMeta.LANG: "en"},
                ),
                (Role.TARGET, Modality.TEXT): text_map(
                    {("translation", "de"): TextView.TEXT},
                    values={TextMeta.LANG: "de"},
                ),
            },
        )

        source = sample[Role.SOURCE, Modality.TEXT]
        target = sample[Role.TARGET, Modality.TEXT]
        self.assertEqual(source.views[TextView.TEXT], "The tea is hot.")
        self.assertEqual(source.meta[TextMeta.LANG], Lang.EN)
        self.assertEqual(target.views[TextView.TEXT], "Der Tee ist heiss.")
        self.assertEqual(target.meta[TextMeta.LANG], Lang.DE)

    def test_audio_and_image_map_helpers_preserve_multi_role_api(self):
        sample = sample_from_row(
            {
                "audio": {"array": [0.1], "sampling_rate": 16_000},
                "image": [[1]],
            },
            items={
                (Role.SOURCE, Modality.AUDIO): audio_map(
                    {"audio": AudioView.WAVEFORM}
                ),
                (Role.TARGET, Modality.IMAGE): image_map(
                    {"image": ImageView.PIXEL}
                ),
            },
        )

        self.assertEqual(
            sample[Role.SOURCE, Modality.AUDIO].views[AudioView.WAVEFORM],
            ([0.1], 16_000),
        )
        self.assertEqual(
            sample[Role.TARGET, Modality.IMAGE].views[ImageView.PIXEL],
            [[1]],
        )

    def test_sample_from_row_rejects_duplicate_references(self):
        with self.assertRaises(ValueError):
            sample_from_row(
                {"text": "hello"},
                items={
                    (Role.DEFAULT, Modality.TEXT): text_map(
                        {"text": TextView.TEXT},
                    )
                },
                text={"text": TextView.TEXT},
            )


if __name__ == "__main__":
    unittest.main()
