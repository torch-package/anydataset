"""Materialize canonical target text with an injected translation backend."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import ClassVar, Protocol

from ..types import Lang, Modality, Role, Sample, TextItem, TextMeta, TextView


class TranslationBackend(Protocol):
    """The narrow backend contract required by :class:`TranslationProvider`."""

    def translate(
        self,
        texts: Sequence[str],
        source_languages: Sequence[Lang],
        target_languages: Sequence[Lang],
    ) -> Sequence[str]: ...


@dataclass
class TranslationProvider:
    """Generate canonical target text from explicit translation requests.

    Input samples contain source text and an empty target text item whose
    ``TextMeta.LANG`` declares the requested language. The provider returns
    sparse target samples; ``SampleMaterializer`` owns source retention,
    schema selection, lineage, and resumable writes.
    """

    output: ClassVar[TextView] = TextView.TEXT

    backend: TranslationBackend
    source_role: Role = Role.SOURCE
    target_role: Role = Role.TARGET

    def __post_init__(self) -> None:
        if not callable(getattr(self.backend, "translate", None)):
            raise TypeError("translation backend must provide translate().")
        if self.source_role is self.target_role:
            raise ValueError("source_role and target_role must be distinct.")

    def __call__(self, sample: Sample) -> Sample:
        return self.call_batch((sample,))[0]

    def call_batch(self, samples: Sequence[Sample]) -> tuple[Sample, ...]:
        if isinstance(samples, (str, bytes)) or not isinstance(samples, Sequence):
            raise TypeError("translation provider expects a sample sequence.")
        if not samples:
            return ()

        texts: list[str] = []
        source_languages: list[Lang] = []
        target_languages: list[Lang] = []
        for sample in samples:
            source = _text_item(sample, self.source_role, require_text=True)
            target = _text_item(sample, self.target_role, require_text=False)
            source_language = _language(source, self.source_role)
            target_language = _language(target, self.target_role)
            if source_language is target_language:
                raise ValueError("translation source and target languages must differ.")
            texts.append(_text(source, self.source_role))
            source_languages.append(source_language)
            target_languages.append(target_language)

        outputs = self.backend.translate(texts, source_languages, target_languages)
        if isinstance(outputs, (str, bytes)) or not isinstance(outputs, Sequence):
            raise TypeError("translation backend must return a sequence of strings.")
        if len(outputs) != len(samples):
            raise ValueError(
                "translation backend output count must match the input batch."
            )

        target_ref = (self.target_role, Modality.TEXT)
        result: list[Sample] = []
        for output, target_language in zip(outputs, target_languages, strict=True):
            if not isinstance(output, str) or not output.strip():
                raise ValueError(
                    "translation backend outputs must be non-empty strings."
                )
            result.append(
                {
                    target_ref: TextItem(
                        views={TextView.TEXT: output},
                        meta={TextMeta.LANG: target_language},
                    )
                }
            )
        return tuple(result)


@dataclass(frozen=True)
class TranslationProviderFactory:
    """Create one translation provider and backend per selected device."""

    backend_factory: Callable[[str], TranslationBackend]
    source_role: Role = Role.SOURCE
    target_role: Role = Role.TARGET

    def __post_init__(self) -> None:
        if not callable(self.backend_factory):
            raise TypeError("backend_factory must be callable.")
        if self.source_role is self.target_role:
            raise ValueError("source_role and target_role must be distinct.")

    def __call__(self, device: str) -> TranslationProvider:
        if not isinstance(device, str) or not device:
            raise ValueError("device must be a non-empty string.")
        return TranslationProvider(
            self.backend_factory(device),
            source_role=self.source_role,
            target_role=self.target_role,
        )

    def with_roles(
        self,
        *,
        source_role: Role,
        target_role: Role,
    ) -> TranslationProviderFactory:
        """Bind one materialization branch to its input and generated roles."""

        return TranslationProviderFactory(
            self.backend_factory,
            source_role=source_role,
            target_role=target_role,
        )


def translation_request(
    sample: Sample,
    target_language: Lang,
    *,
    source_role: Role = Role.SOURCE,
    target_role: Role = Role.TARGET,
) -> Sample:
    """Bind a generated text role and language to one source sample."""

    if not isinstance(target_language, Lang) or target_language is Lang.UND:
        raise ValueError("target_language must be a declared Lang value.")
    if not isinstance(source_role, Role) or not isinstance(target_role, Role):
        raise TypeError("translation roles must be Role values.")
    if source_role is target_role:
        raise ValueError("translation source and target roles must differ.")
    _text_item(sample, source_role, require_text=True)
    target_ref = (target_role, Modality.TEXT)
    existing = sample.get(target_ref)
    if existing is not None:
        if not isinstance(existing, TextItem):
            raise TypeError("translation target reference must contain a TextItem.")
        if TextView.TEXT in existing.views:
            raise ValueError("translation request target text is already populated.")
        current = existing.meta.get(TextMeta.LANG)
        if current is not None and current is not target_language:
            raise ValueError(
                "translation request target language conflicts with the sample."
            )
        target = TextItem(
            views=existing.views,
            meta={**existing.meta, TextMeta.LANG: target_language},
        )
    else:
        target = TextItem(meta={TextMeta.LANG: target_language})
    result = dict(sample)
    result[target_ref] = target
    return result


def _text_item(sample: Sample, role: Role, *, require_text: bool) -> TextItem:
    reference = (role, Modality.TEXT)
    item = sample.get(reference)
    if not isinstance(item, TextItem):
        raise TypeError(f"translation {role.value} reference must contain a TextItem.")
    if require_text:
        _text(item, role)
    return item


def _text(item: TextItem, role: Role) -> str:
    value = item.views.get(TextView.TEXT)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"translation {role.value} text must be non-empty.")
    return value


def _language(item: TextItem, role: Role) -> Lang:
    value = item.meta.get(TextMeta.LANG)
    if not isinstance(value, Lang) or value is Lang.UND:
        raise ValueError(f"translation {role.value} text requires a declared language.")
    return value


__all__ = [
    "TranslationBackend",
    "TranslationProvider",
    "TranslationProviderFactory",
    "translation_request",
]
