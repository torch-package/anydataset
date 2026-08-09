from __future__ import annotations

from collections.abc import Sequence

import pytest

from anydataset.provider import TranslationProvider, translation_request
from anydataset.store import TranslationMaterializer, translation_schema
from anydataset.types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView


class _Translator:
    def __init__(self, outputs: Sequence[str]) -> None:
        self.outputs = outputs
        self.calls: list[tuple[list[str], list[Lang], list[Lang]]] = []

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]:
        self.calls.append((list(texts), list(source_languages), list(target_languages)))
        return self.outputs


def test_translation_provider_materializes_sparse_target_samples() -> None:
    backend = _Translator(("Hello", "World"))
    provider = TranslationProvider(backend)
    samples = (
        translation_request(_source("你好", Lang.ZH), Lang.EN),
        translation_request(_source("世界", Lang.ZH), Lang.EN),
    )

    outputs = provider.call_batch(samples)

    assert backend.calls == [
        (["你好", "世界"], [Lang.ZH, Lang.ZH], [Lang.EN, Lang.EN])
    ]
    assert [
        output[Role.TARGET, Modality.TEXT].views[TextView.TEXT]
        for output in outputs
    ] == ["Hello", "World"]
    assert all(set(output) == {(Role.TARGET, Modality.TEXT)} for output in outputs)
    assert all(
        output[Role.TARGET, Modality.TEXT].meta[TextMeta.LANG] is Lang.EN
        for output in outputs
    )


def test_translation_request_preserves_source_and_binds_empty_target() -> None:
    source = _source("hello", Lang.EN)

    request = translation_request(source, Lang.FR)

    assert request[Role.SOURCE, Modality.TEXT] is source[Role.SOURCE, Modality.TEXT]
    target = request[Role.TARGET, Modality.TEXT]
    assert target.views == {}
    assert target.meta == {TextMeta.LANG: Lang.FR}


def test_translation_provider_rejects_invalid_backend_output() -> None:
    request = translation_request(_source("hello", Lang.EN), Lang.FR)

    with pytest.raises(ValueError, match="output count"):
        TranslationProvider(_Translator(())).call_batch((request,))
    with pytest.raises(ValueError, match="non-empty"):
        TranslationProvider(_Translator((" ",)))(request)


def test_translation_provider_requires_explicit_target_language() -> None:
    sample = {
        **_source("hello", Lang.EN),
        (Role.TARGET, Modality.TEXT): TextItem(),
    }

    with pytest.raises(ValueError, match="target text requires a declared language"):
        TranslationProvider(_Translator(("bonjour",)))(sample)


def test_translation_materializer_owns_default_canonical_contract() -> None:
    materializer = TranslationMaterializer("translations")

    assert materializer.output is TextView.TEXT
    assert materializer.keep_schema == {
        (Role.SOURCE, Modality.TEXT): translation_schema()[
            Role.SOURCE, Modality.TEXT
        ]
    }
    assert materializer.schema == translation_schema()


def _source(text: str, language: Lang) -> Sample:
    return {
        (Role.SOURCE, Modality.TEXT): TextItem(
            views={TextView.TEXT: text},
            meta={TextMeta.LANG: language},
        )
    }
