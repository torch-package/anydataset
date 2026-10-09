from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import auto
from io import BytesIO
from math import isfinite
from numbers import Real
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Generic,
    Literal,
    Self,
    TypeVar,
    Union,
    cast,
    overload,
)

from typing_extensions import TypedDict

from .._immutable import Immutable
from ._enum import _StrEnum
from .language import Lang

KeyT = TypeVar("KeyT")
ValueT = TypeVar("ValueT")
ViewT = TypeVar("ViewT")
MetaT = TypeVar("MetaT")

if TYPE_CHECKING:
    from torch import Tensor


def _select(
    values: Mapping[KeyT, ValueT],
    keys: Iterable[KeyT],
) -> Mapping[KeyT, ValueT]:
    return {key: values[key] for key in keys}


def _restore_state(value: Immutable, state: object, kind: str) -> None:
    if not isinstance(state, dict):
        raise TypeError(f"invalid {kind} pickle state.")
    if any(not isinstance(name, str) for name in state):
        raise TypeError(f"invalid {kind} pickle state.")
    if not {"views", "meta"}.issubset(state):
        raise ValueError(f"{kind} pickle state is missing required fields.")
    for name, field_value in state.items():
        if name != "_immutable_sealed":
            setattr(value, name, field_value)


@dataclass(unsafe_hash=True)
class _Requirement(Immutable, Generic[ViewT, MetaT]):
    views: frozenset[ViewT] = frozenset()
    meta: frozenset[MetaT] = frozenset()

    def __post_init__(self) -> None:
        self.seal()

    def __setstate__(self, state: object) -> None:
        _restore_state(self, state, "requirement")
        self.__post_init__()

    @classmethod
    def from_iter(
        cls,
        views: Iterable[ViewT],
        meta: Iterable[MetaT],
    ) -> Self:
        return cls(
            views=frozenset(views),
            meta=frozenset(meta),
        )


@dataclass
class _Item(Immutable, Generic[ViewT, MetaT]):
    views: Mapping[ViewT, Any] = field(default_factory=dict)
    meta: Mapping[MetaT, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.views = _mapping("item.views", self.views)
        self.meta = _mapping("item.meta", self.meta)
        self.seal()

    def __getstate__(self) -> dict[str, Any]:
        state = dict(vars(self))
        state["views"] = dict(self.views)
        state["meta"] = dict(self.meta)
        return state

    def __setstate__(self, state: object) -> None:
        _restore_state(self, state, "item")
        self.__post_init__()

    def select_by(
        self,
        requirement: _Requirement[ViewT, MetaT],
    ) -> Self:
        return type(self)(
            views=_select(self.views, requirement.views),
            meta=_select(self.meta, requirement.meta),
        )


class AudioMeta(_StrEnum):
    DURATION = auto()
    LABEL = auto()
    LABELS = auto()
    SPEAKER_ID = auto()


class AudioView(_StrEnum):
    WAVEFORM = auto()
    FILE = auto()
    BICODEC = auto()
    LONGCAT = auto()
    DAC = auto()
    STABLE = auto()
    UNICODEC = auto()
    GLM4 = auto()
    SPEAKERS = auto()
    SPEAKER_LENGTHS = auto()


_FRAME_CODE_VIEWS = frozenset(
    {
        AudioView.LONGCAT,
        AudioView.DAC,
        AudioView.STABLE,
        AudioView.UNICODEC,
        AudioView.GLM4,
    }
)


@dataclass(frozen=True)
class FileBytes:
    """Immutable in-memory file contents with a preserved filename suffix."""

    data: bytes = field(repr=False)
    suffix: str

    def __post_init__(self) -> None:
        if not isinstance(self.data, bytes):
            raise TypeError("FileBytes.data must be bytes.")
        if not isinstance(self.suffix, str):
            raise TypeError("FileBytes.suffix must be a string.")
        if (
            len(self.suffix) < 2
            or not self.suffix.startswith(".")
            or "." in self.suffix[1:]
            or "/" in self.suffix
            or "\\" in self.suffix
        ):
            raise ValueError(
                "FileBytes.suffix must be one filename suffix such as '.flac'."
            )

    def open(self) -> BytesIO:
        """Return a fresh seekable in-memory stream for the file contents."""

        return BytesIO(self.data)


# Structured audio tokenizer outputs use mappings so their serialized field
# names remain independent from AnyTrain's concrete result dataclasses.
SemanticAcousticView = TypedDict(
    "SemanticAcousticView",
    {
        "semantic": "Tensor",
        "acoustic": "Tensor",
    },
)


# ``global`` is a Python keyword, so this public mapping contract requires the
# functional TypedDict syntax to preserve the serialized key exactly.
SemanticGlobalView = TypedDict(
    "SemanticGlobalView",
    {
        "semantic": "Tensor",
        "global": "Tensor",
    },
)


@dataclass
class AudioItem(_Item[AudioView, AudioMeta]):
    views: Mapping[AudioView, Any] = field(default_factory=dict)
    meta: Mapping[AudioMeta, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.views = _enum_mapping("AudioItem.views", self.views, AudioView)
        self.meta = _enum_mapping("AudioItem.meta", self.meta, AudioMeta)
        self.seal()

    def waveform(self) -> tuple[Tensor, int]:
        """Return the validated canonical waveform view."""

        value = _required(
            self.views,
            AudioView.WAVEFORM,
            "AudioItem is missing AudioView.WAVEFORM.",
        )
        if not isinstance(value, tuple) or len(value) != 2:
            raise TypeError(
                "AudioView.WAVEFORM must be a (waveform, sample_rate) tuple."
            )
        waveform, sample_rate = value
        tensor = _tensor(waveform, "AudioView.WAVEFORM waveform")
        if isinstance(sample_rate, bool) or not isinstance(sample_rate, int):
            raise TypeError("AudioView.WAVEFORM sample rate must be an integer.")
        if sample_rate <= 0:
            raise ValueError("AudioView.WAVEFORM sample rate must be positive.")
        return tensor, sample_rate

    def frame_codes(self, view: AudioView) -> Tensor:
        """Return one validated frame-code tensor with shape [frame, codebook]."""

        if not isinstance(view, AudioView):
            raise TypeError("frame code view must be an AudioView.")
        if view not in _FRAME_CODE_VIEWS:
            raise ValueError(f"AudioView.{view.name} is not a frame-code view.")
        value = _required(
            self.views,
            view,
            f"AudioItem is missing AudioView.{view.name}.",
        )
        return _code_tensor(value, f"AudioView.{view.name}")

    @overload
    def tokenizer_codes(
        self,
        view: Literal[AudioView.BICODEC],
        *,
        frame_aligned: bool = False,
    ) -> SemanticGlobalView: ...

    @overload
    def tokenizer_codes(
        self,
        view: Literal[AudioView.LONGCAT],
        *,
        frame_aligned: bool = False,
    ) -> Tensor | SemanticAcousticView: ...

    @overload
    def tokenizer_codes(
        self,
        view: Literal[
            AudioView.DAC,
            AudioView.STABLE,
            AudioView.UNICODEC,
            AudioView.GLM4,
        ],
        *,
        frame_aligned: bool = False,
    ) -> Tensor: ...

    @overload
    def tokenizer_codes(
        self,
        view: AudioView,
        *,
        frame_aligned: bool = False,
    ) -> Tensor | SemanticAcousticView | SemanticGlobalView: ...

    def tokenizer_codes(
        self,
        view: AudioView,
        *,
        frame_aligned: bool = False,
    ) -> Tensor | SemanticAcousticView | SemanticGlobalView:
        """Return the validated payload variant for one audio-tokenizer view."""

        if not isinstance(view, AudioView):
            raise TypeError("audio tokenizer view must be an AudioView.")
        if not isinstance(frame_aligned, bool):
            raise TypeError("frame_aligned must be a boolean.")
        if view is AudioView.BICODEC:
            return self.semantic_global()
        if view is AudioView.LONGCAT:
            value = _required(
                self.views,
                view,
                "AudioItem is missing AudioView.LONGCAT.",
            )
            if isinstance(value, Mapping):
                return self.semantic_acoustic(frame_aligned=frame_aligned)
        return self.frame_codes(view)

    def semantic_acoustic(
        self,
        *,
        frame_aligned: bool = False,
    ) -> SemanticAcousticView:
        """Return the validated canonical LongCat semantic/acoustic view."""

        if not isinstance(frame_aligned, bool):
            raise TypeError("frame_aligned must be a boolean.")
        value = _required(
            self.views,
            AudioView.LONGCAT,
            "AudioItem is missing AudioView.LONGCAT.",
        )
        fields = _code_mapping(
            value,
            view=AudioView.LONGCAT,
            keys=("semantic", "acoustic"),
        )
        semantic = _code_tensor(
            fields["semantic"],
            "AudioView.LONGCAT semantic codes",
        )
        acoustic = _code_tensor(
            fields["acoustic"],
            "AudioView.LONGCAT acoustic codes",
        )
        if frame_aligned and semantic.shape[0] != acoustic.shape[0]:
            raise ValueError(
                "AudioView.LONGCAT semantic and acoustic codes must align on frames."
            )
        return {"semantic": semantic, "acoustic": acoustic}

    def semantic_global(self) -> SemanticGlobalView:
        """Return the validated canonical BiCodec semantic/global view."""

        value = _required(
            self.views,
            AudioView.BICODEC,
            "AudioItem is missing AudioView.BICODEC.",
        )
        fields = _code_mapping(
            value,
            view=AudioView.BICODEC,
            keys=("semantic", "global"),
        )
        return {
            "semantic": _code_tensor(
                fields["semantic"],
                "AudioView.BICODEC semantic codes",
            ),
            "global": _code_tensor(
                fields["global"],
                "AudioView.BICODEC global codes",
                axis="unit",
            ),
        }

    def duration(self) -> float:
        """Return finite, non-negative canonical duration metadata in seconds."""

        value = _required(
            self.meta,
            AudioMeta.DURATION,
            "AudioItem is missing AudioMeta.DURATION.",
        )
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError("AudioMeta.DURATION must be a number.")
        try:
            duration = float(value)
        except OverflowError as exc:
            raise ValueError(
                "AudioMeta.DURATION must be finite and non-negative."
            ) from exc
        if not isfinite(duration) or duration < 0.0:
            raise ValueError("AudioMeta.DURATION must be finite and non-negative.")
        return duration


class ImageMeta(_StrEnum):
    LABEL = auto()


class ImageView(_StrEnum):
    PIXEL = auto()


@dataclass
class ImageItem(_Item[ImageView, ImageMeta]):
    views: Mapping[ImageView, Any] = field(default_factory=dict)
    meta: Mapping[ImageMeta, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.views = _enum_mapping("ImageItem.views", self.views, ImageView)
        self.meta = _enum_mapping("ImageItem.meta", self.meta, ImageMeta)
        self.seal()


class TextMeta(_StrEnum):
    LANG = auto()
    SOURCE_INDEX = auto()
    # Per-sample structured payload (e.g. hotword/term gloss entries) carried
    # beside the text; a sequence of mappings, validated by _text_meta_mapping.
    HOTWORDS = auto()
    # Guaranteed no-hit term candidates for a sample (distractor sampling pool).
    HOTWORD_POOL = auto()


class TextView(_StrEnum):
    TEXT = auto()
    SPEAKERS = auto()


@dataclass
class TextItem(_Item[TextView, TextMeta]):
    views: Mapping[TextView, Any] = field(default_factory=dict)
    meta: Mapping[TextMeta, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.views = _enum_mapping("TextItem.views", self.views, TextView)
        self.meta = _text_meta_mapping("TextItem.meta", self.meta)
        self.seal()

    def text(self) -> str:
        """Return the validated canonical scalar text view."""

        value = _required(
            self.views,
            TextView.TEXT,
            "TextItem is missing TextView.TEXT.",
        )
        if not isinstance(value, str):
            raise TypeError("TextView.TEXT must be a string.")
        return value

    def language(self) -> Lang:
        """Return the validated canonical scalar language metadata."""

        value = _required(
            self.meta,
            TextMeta.LANG,
            "TextItem is missing TextMeta.LANG.",
        )
        if not isinstance(value, Lang):
            raise TypeError("TextMeta.LANG must be a scalar Lang value.")
        return value

    def hotwords(self) -> tuple[Mapping[str, Any], ...] | None:
        """Return the optional per-sample hotword/term gloss entries."""

        value = self.meta.get(TextMeta.HOTWORDS)
        if value is None:
            return None
        return tuple(MappingProxyType(entry) for entry in value)

    def hotword_pool(self) -> tuple[Mapping[str, Any], ...] | None:
        """Return the optional guaranteed no-hit distractor candidates."""

        value = self.meta.get(TextMeta.HOTWORD_POOL)
        if value is None:
            return None
        return tuple(MappingProxyType(entry) for entry in value)


@dataclass(unsafe_hash=True)
class AudioReq(
    _Requirement[
        AudioView,
        AudioMeta,
    ]
):
    views: frozenset[AudioView] = frozenset()
    meta: frozenset[AudioMeta] = frozenset()

    def __post_init__(self) -> None:
        self.views = _enum_keys("AudioReq.views", self.views, AudioView)
        self.meta = _enum_keys("AudioReq.meta", self.meta, AudioMeta)
        self.seal()


@dataclass(unsafe_hash=True)
class ImageReq(
    _Requirement[
        ImageView,
        ImageMeta,
    ]
):
    views: frozenset[ImageView] = frozenset()
    meta: frozenset[ImageMeta] = frozenset()

    def __post_init__(self) -> None:
        self.views = _enum_keys("ImageReq.views", self.views, ImageView)
        self.meta = _enum_keys("ImageReq.meta", self.meta, ImageMeta)
        self.seal()


@dataclass(unsafe_hash=True)
class TextReq(
    _Requirement[
        TextView,
        TextMeta,
    ]
):
    views: frozenset[TextView] = frozenset()
    meta: frozenset[TextMeta] = frozenset()

    def __post_init__(self) -> None:
        self.views = _enum_keys("TextReq.views", self.views, TextView)
        self.meta = _enum_keys("TextReq.meta", self.meta, TextMeta)
        self.seal()


def _enum_mapping(name: str, value: object, key_type: type[KeyT]) -> Mapping[KeyT, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    output = dict(value)
    if any(not isinstance(key, key_type) for key in output):
        raise TypeError(f"{name} keys must be {key_type.__name__} values.")
    return MappingProxyType(output)


def _mapping(name: str, value: object) -> Mapping[Any, Any]:
    if not isinstance(value, Mapping):
        raise TypeError(f"{name} must be a mapping.")
    return MappingProxyType(dict(value))


def _required(
    values: Mapping[KeyT, ValueT],
    key: KeyT,
    message: str,
) -> ValueT:
    try:
        return values[key]
    except KeyError as exc:
        raise ValueError(message) from exc


def _tensor(value: object, name: str) -> Tensor:
    from torch import Tensor

    if not isinstance(value, Tensor):
        raise TypeError(f"{name} must be a Tensor.")
    return value


def _code_tensor(value: object, name: str, *, axis: str = "frame") -> Tensor:
    import torch

    codes = _tensor(value, name)
    if codes.ndim != 2:
        raise ValueError(f"{name} must have shape [{axis}, codebook].")
    if codes.numel() == 0:
        raise ValueError(f"{name} must not be empty.")
    if codes.dtype == torch.bool or codes.is_floating_point() or codes.is_complex():
        raise TypeError(f"{name} must contain integer code ids.")
    if bool((codes < 0).any().item()):
        raise ValueError(f"{name} must contain non-negative code ids.")
    return codes


def _code_mapping(
    value: object,
    *,
    view: AudioView,
    keys: tuple[str, str],
) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        names = "/".join(keys)
        raise TypeError(f"AudioView.{view.name} must be a {names} mapping.")
    fields = cast(Mapping[object, object], value)
    if set(fields) != set(keys):
        quoted = " and ".join(repr(key) for key in keys)
        raise ValueError(f"AudioView.{view.name} must contain exactly {quoted}.")
    return cast(Mapping[str, object], fields)


def _text_meta_mapping(name: str, value: object) -> Mapping[TextMeta, Any]:
    output = _enum_mapping(name, value, TextMeta)
    lang = output.get(TextMeta.LANG)
    if lang is not None and not _lang_value(lang):
        raise TypeError(
            "TextMeta.LANG must be a Lang value or sequence of Lang values."
        )
    source_index = output.get(TextMeta.SOURCE_INDEX)
    if source_index is not None and not _source_index_value(source_index):
        raise TypeError(
            "TextMeta.SOURCE_INDEX must be an integer or sequence of integers."
        )
    hotwords = output.get(TextMeta.HOTWORDS)
    if hotwords is not None and not _hotwords_value(hotwords):
        raise TypeError(
            "TextMeta.HOTWORDS must be a sequence of term-entry mappings."
        )
    pool = output.get(TextMeta.HOTWORD_POOL)
    if pool is not None and not _hotwords_value(pool):
        raise TypeError(
            "TextMeta.HOTWORD_POOL must be a sequence of term-entry mappings."
        )
    return output


def _hotwords_value(value: object) -> bool:
    if not isinstance(value, (list, tuple)):
        return False
    return all(
        isinstance(entry, Mapping) and all(isinstance(key, str) for key in entry)
        for entry in value
    )


def _lang_value(value: object) -> bool:
    if isinstance(value, Lang):
        return True
    if isinstance(value, str):
        return False
    if not isinstance(value, Sequence):
        return False
    return all(isinstance(item, Lang) for item in value)


def _source_index_value(value: object) -> bool:
    if isinstance(value, bool):
        return False
    if isinstance(value, int):
        return True
    if not isinstance(value, Sequence):
        return False
    return all(not isinstance(item, bool) and isinstance(item, int) for item in value)


def _enum_keys(name: str, value: object, key_type: type[KeyT]) -> frozenset[KeyT]:
    if not isinstance(value, Iterable):
        raise TypeError(f"{name} must be an iterable of {key_type.__name__} values.")
    try:
        output = frozenset(cast(Iterable[KeyT], value))
    except TypeError as exc:
        raise TypeError(
            f"{name} must be an iterable of {key_type.__name__} values."
        ) from exc
    if any(not isinstance(key, key_type) for key in output):
        raise TypeError(f"{name} must contain {key_type.__name__} values.")
    return output


View = Union[AudioView, ImageView, TextView]
Meta = Union[AudioMeta, ImageMeta, TextMeta]
Item = Union[AudioItem, ImageItem, TextItem]
Requirement = Union[AudioReq, ImageReq, TextReq]


class Role(_StrEnum):
    DEFAULT = auto()
    SOURCE = auto()
    TARGET = auto()


class Modality(_StrEnum):
    AUDIO = auto()
    IMAGE = auto()
    TEXT = auto()

    def item_type(self) -> type[Item]:
        if self is Modality.AUDIO:
            return AudioItem
        if self is Modality.IMAGE:
            return ImageItem
        if self is Modality.TEXT:
            return TextItem
        raise ValueError(f"Unsupported modality: {self!r}.")

    def view_type(self) -> type[View]:
        if self is Modality.AUDIO:
            return AudioView
        if self is Modality.IMAGE:
            return ImageView
        if self is Modality.TEXT:
            return TextView
        raise ValueError(f"Unsupported modality: {self!r}.")

    def meta_type(self) -> type[Meta]:
        if self is Modality.AUDIO:
            return AudioMeta
        if self is Modality.IMAGE:
            return ImageMeta
        if self is Modality.TEXT:
            return TextMeta
        raise ValueError(f"Unsupported modality: {self!r}.")

    def requirement_type(self) -> type[Requirement]:
        if self is Modality.AUDIO:
            return AudioReq
        if self is Modality.IMAGE:
            return ImageReq
        if self is Modality.TEXT:
            return TextReq
        raise ValueError(f"Unsupported modality: {self!r}.")

    def item(
        self,
        *,
        views: Mapping[Any, Any],
        meta: Mapping[Any, Any],
    ) -> Item:
        return self.item_type()(views=views, meta=meta)

    def view(self, value: str) -> View:
        return self.view_type()(value)

    def requirement(
        self,
        views: Iterable[Any],
        meta: Iterable[Any],
    ) -> Requirement:
        return self.requirement_type().from_iter(views, meta)


Reference = tuple[Role, Modality]
ItemTransform = Callable[[Item], Item]
Transforms = Mapping[Reference, ItemTransform]
Schema = Mapping[Reference, Requirement]
Sample = Mapping[Reference, Item]
