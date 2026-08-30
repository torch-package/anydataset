"""Side-effect-free guards for datasets whose physical source is not prepared."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache
from importlib import import_module
from typing import TYPE_CHECKING, Any, cast

if TYPE_CHECKING:
    from .abc import AnyDataset


# Optional wrappers can be imported after this module is first used (for
# example, a caller may import ``anydataset.dataset`` and construct a reader
# before importing ``anydataset.filter``).  Keep one stable sentinel so a
# failed early import can be retried without rebuilding the core type table.
_MISSING_GUARD_TYPE = type("_MissingGuardType", (), {})
_OPTIONAL_WRAPPER_SPECS = (
    ("decision_selection", "..filter._selection", "_DecisionSelection"),
    (
        "referenced_selection",
        "..filter._selection",
        "_ReferencedDecisionSelection",
    ),
    ("live_decision_selection", "..filter._selection", "_LiveDecisionSelection"),
    ("dataset_adapter", ".._translation.dataset", "DatasetAdapter"),
    ("reject_replace", "..filter.online", "RejectReplaceDataset"),
)


def unprepared_anydataset(value: object) -> AnyDataset | None:
    """Find an unprepared :class:`AnyDataset` below known dataset wrappers.

    The traversal deliberately uses private storage fields instead of public
    properties.  A public ``dataset``/``segments`` property is allowed to
    prepare a physical source, which would defeat the purpose of a foreground
    reader guard.  Unknown objects are treated as leaves rather than guessed
    through arbitrary attributes.
    """

    # Resolve wrapper classes dynamically.  Every wrapper imports this module,
    # so static imports here would create an import cycle (and make the type
    # checker reject otherwise harmless side-effect-free guards).  The cache
    # keeps the dynamic lookup off the hot path after the first invocation.
    types = _wrapper_types()
    _refresh_optional_wrapper_types(types)
    any_dataset_type = types["any_dataset"]

    stack: list[object] = [value]
    seen: set[int] = set()
    while stack:
        current = stack.pop()
        marker = id(current)
        if marker in seen:
            continue
        seen.add(marker)

        if isinstance(current, any_dataset_type):
            prepared = _attribute(current, "_dataset")
            if prepared is None:
                return cast(Any, current)
            # A custom source can itself return a wrapper.  Inspect it without
            # touching AnyDataset.dataset, whose property performs prepare().
            stack.append(prepared)
            continue

        children: Iterable[object] | None = None
        if isinstance(current, types["dataset_universe"]):
            # Identity providers are part of the universe contract and may
            # themselves be wrappers around a physical source.  Traverse them
            # without touching the public ``dataset`` property.
            children = (
                _attribute(current, "_dataset"),
                _attribute(current, "_sample_identity"),
                _attribute(current, "_index_identity"),
            )
        elif isinstance(current, types["selection_view"]):
            # A SelectionView can retain resources and selections whose
            # universes are not the view's target universe (notably an
            # append-only lineage projection).  Omitting these lets a later
            # ``len(selection)`` prepare an unrelated source implicitly.
            children = (
                (_attribute(current, "universe"),)
                + _stored_children(_attribute(current, "selections", ()))
                + _stored_children(_attribute(current, "resources", ()))
            )
        elif isinstance(current, types["live_selection_view"]):
            children = (
                (_attribute(current, "_universe"),)
                + _stored_children(_attribute(current, "_selections", ()))
                + _stored_children(_attribute(current, "_resources", ()))
            )
        elif isinstance(current, types["projected_selection"]):
            children = (
                _attribute(current, "source"),
                _attribute(current, "_universe"),
            )
        elif isinstance(current, types["lineage_selection"]):
            children = (
                _attribute(current, "source"),
                _attribute(current, "universe"),
            )
        elif isinstance(current, types["prefix_selection"]):
            children = (
                _attribute(current, "source"),
                _attribute(current, "universe"),
            )
        elif isinstance(current, types["borrowed_selection"]):
            children = (_attribute(current, "selection"),)
        elif isinstance(current, types["static_selection"]):
            children = (_attribute(current, "decision_set"),)
        elif isinstance(current, types["decision_set"]):
            children = (_attribute(current, "universe"),)
        elif isinstance(current, types["ordered_index"]):
            children = (_attribute(current, "_dataset"),)
        elif isinstance(current, types["index_selection"]):
            children = (_attribute(current, "_universe"),)
        elif isinstance(current, types["speaker_id"]):
            children = (_attribute(current, "_dataset"),)
        elif isinstance(current, types["speaker_cartesian"]):
            children = (_attribute(current, "_dataset"),)
        elif isinstance(current, types["namespaced_concat"]):
            children = _branch_children(_attribute(current, "_branches", ()))
        elif isinstance(current, types["audio_waveform"]):
            children = (_attribute(current, "_dataset"),)
        elif isinstance(current, types["segmented"]):
            children = _segment_children(_attribute(current, "_segments", ()))
        elif isinstance(current, types["speech_grid"]):
            children = (_attribute(current, "_cells"),)
        elif isinstance(current, types["audited"]):
            # AuditedMapDataset stores the wrapped Dataset in a normal
            # attribute; reading __dict__ avoids its forwarding __getattr__.
            state = _attribute(current, "__dict__", {})
            children = (state.get("dataset"),) if isinstance(state, dict) else ()
        elif isinstance(current, types["subset"]):
            children = (_attribute(current, "dataset"),)
        elif isinstance(current, types["concat"]):
            children = _stored_children(_attribute(current, "datasets", ()))
        elif isinstance(current, types["decision_selection"]):
            children = (_attribute(current, "universe"),)
        elif isinstance(current, types["referenced_selection"]):
            children = (_attribute(current, "_universe"),)
        elif isinstance(current, types["live_decision_selection"]):
            children = (
                _attribute(current, "_universe"),
                _attribute(current, "_decision_input"),
            )
        elif isinstance(current, types["dataset_adapter"]):
            children = (_attribute(current, "_dataset"),)
        elif isinstance(current, types["reject_replace"]):
            children = (_attribute(current, "_dataset"),)

        if children is not None:
            stack.extend(child for child in children if child is not None)

    return None


def _attribute(value: object, name: str, default: object = None) -> object:
    """Read a known storage attribute without invoking ``__getattr__``."""

    try:
        return object.__getattribute__(value, name)
    except AttributeError:
        return default


def _stored_children(value: object) -> tuple[object, ...]:
    """Expand a known tuple/list storage field without invoking iteration hooks."""

    if isinstance(value, (tuple, list)):
        return tuple(value)
    return () if value is None else (value,)


def _branch_children(value: object) -> tuple[object, ...]:
    """Extract wrapped datasets from the validated concat branch storage."""

    if not isinstance(value, (tuple, list)):
        return ()
    children: list[object] = []
    for branch in value:
        if isinstance(branch, (tuple, list)) and len(branch) == 2:
            children.append(branch[1])
    return tuple(children)


def _segment_children(value: object) -> tuple[object, ...]:
    """Extract wrapped datasets from the validated segment storage."""

    if not isinstance(value, (tuple, list)):
        return ()
    return tuple(_attribute(segment, "dataset") for segment in value)


@lru_cache(maxsize=1)
def _wrapper_types() -> dict[str, type[Any]]:
    """Load the concrete wrapper classes without a static import cycle."""

    def resolve(module: str, name: str) -> type[Any]:
        return cast(type[Any], getattr(import_module(module, __package__), name))

    values = {
        "any_dataset": resolve(".abc", "AnyDataset"),
        "dataset_universe": resolve(".view", "DatasetUniverse"),
        "selection_view": resolve(".view", "SelectionView"),
        "live_selection_view": resolve(".view", "_LiveSelectionView"),
        "projected_selection": resolve(".view", "_AppendOnlyProjectedSelection"),
        "lineage_selection": resolve(".view", "_LineageSelection"),
        "prefix_selection": resolve(".view", "_PrefixProjectionSelection"),
        "borrowed_selection": resolve(".view", "_BorrowedSelection"),
        "static_selection": resolve(".view", "StaticSelection"),
        "decision_set": resolve(".view", "DecisionSet"),
        "ordered_index": resolve(".index_view", "OrderedIndexView"),
        "index_selection": resolve(".selection", "IndexSelection"),
        "speaker_id": resolve(".speaker", "SpeakerIdDataset"),
        "speaker_cartesian": resolve(".speaker", "SpeakerCartesianDataset"),
        "namespaced_concat": resolve(".composition", "NamespacedConcatDataset"),
        "audio_waveform": resolve(".composition", "AudioWaveformView"),
        "segmented": resolve("._segment", "SegmentedDataset"),
        "speech_grid": resolve(".morphology.grid", "SpeechGridView"),
        "audited": resolve(".audit", "AuditedMapDataset"),
        "subset": resolve("torch.utils.data", "Subset"),
        "concat": resolve("torch.utils.data", "ConcatDataset"),
    }
    # Optional edges are resolved independently so a partially imported
    # module does not disable guards for the other wrappers.  A later call to
    # ``_refresh_optional_wrapper_types`` retries entries that were not
    # importable during this first pass.
    values.update(
        {key: _MISSING_GUARD_TYPE for key, _module, _name in _OPTIONAL_WRAPPER_SPECS}
    )
    _refresh_optional_wrapper_types(values, resolver=resolve)
    return values


def _refresh_optional_wrapper_types(
    values: dict[str, type[Any]],
    *,
    resolver: Any | None = None,
) -> None:
    """Best-effort refresh of wrappers that may be imported later.

    ``_wrapper_types`` is cached because guard calls sit on several read hot
    paths.  Optional filter/translation modules can, however, be unavailable
    during the first call while their parent package is still importing.  A
    missing entry is therefore retried on subsequent calls; successful
    lookups remain cached in the shared table.
    """

    if resolver is None:
        def _default_resolver(module: str, name: str) -> type[Any]:
            return cast(type[Any], getattr(import_module(module, __package__), name))

        active_resolver = _default_resolver
    else:
        active_resolver = resolver

    for key, module, name in _OPTIONAL_WRAPPER_SPECS:
        if values.get(key) is not _MISSING_GUARD_TYPE:
            continue
        try:
            values[key] = active_resolver(module, name)
        except (ImportError, AttributeError):
            # The optional module may still be in a parent import.  Keep the
            # stable sentinel and retry on the next guard invocation.
            continue


def require_prepared(
    value: object,
    operation: str,
    *,
    allow_scan: bool = False,
    allow_prepare: bool = False,
    allow_store_prepare: bool = False,
) -> None:
    """Reject a foreground operation that would implicitly prepare a source."""

    if type(allow_scan) is not bool:
        raise TypeError("allow_scan must be a boolean.")
    if type(allow_prepare) is not bool:
        raise TypeError("allow_prepare must be a boolean.")
    if type(allow_store_prepare) is not bool:
        raise TypeError("allow_store_prepare must be a boolean.")
    # Preparing one branch can reveal another nested physical source (for
    # example a custom source returning a wrapper).  Keep resolving until the
    # complete graph is ready, while detecting a broken prepare() contract that
    # leaves the same source unprepared forever.
    prepared_ids: set[int] = set()
    while True:
        unprepared = unprepared_anydataset(value)
        if unprepared is None:
            return
        marker = _attribute(unprepared, "_prepared_before_pickle", False)
        if type(marker) is not bool:
            raise TypeError("_prepared_before_pickle must be a boolean when provided.")
        spec = _attribute(unprepared, "spec")
        source = _attribute(spec, "source")
        source_key = _attribute(source, "value", source)
        permitted = (
            allow_scan
            or allow_prepare
            or marker
            or (allow_store_prepare and source_key == "store")
        )
        if not permitted:
            raise RuntimeError(
                f"{operation}() requires a prepared AnyDataset by default; call "
                "prepare() first or pass allow_scan=True for an explicit source "
                "preparation."
            )
        identity = id(unprepared)
        if identity in prepared_ids:
            raise RuntimeError(
                f"{operation}() source prepare() did not install a prepared dataset."
            )
        prepared_ids.add(identity)
        # A marker denotes a source intentionally dropped for worker reopen;
        # preparing it is safe even though this is otherwise a foreground read.
        unprepared.prepare()


__all__: list[str] = []
