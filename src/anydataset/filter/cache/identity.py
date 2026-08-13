from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from ...cache import anydataset_home
from ...dataset.abc import AnyDataset, MapStyleABC
from ...store.manifest.schema import STORE_SCHEMA_VERSION
from ...store.reader import StoreDataset, read_store_manifest
from ...types import Source, Spec
from .generations import filter_generation_lock_path
from .._rule import rule_cache_key, rule_identity
from ..types import _Rule

FilterBase = MapStyleABC


def filter_base(
    dataset: object,
    *,
    input_id: str | None = None,
    allow_logical: bool = False,
) -> FilterBase:
    if isinstance(dataset, (AnyDataset, StoreDataset)):
        return dataset
    if allow_logical and isinstance(dataset, MapStyleABC):
        if input_id is None and dataset_universe_id(dataset) is None:
            raise ValueError(
                "input_id is required to filter a logical map-style dataset "
                "without universe_id()."
            )
        return dataset
    raise TypeError("dataset must be an AnyDataset or StoreDataset.")


def filter_spec(dataset: FilterBase) -> Spec:
    if isinstance(dataset, AnyDataset):
        return dataset.spec
    if isinstance(dataset, StoreDataset):
        return Spec(
            source=Source.STORE,
            path=str(dataset.root),
            split=dataset.manifest.split,
        )
    raise TypeError("dataset must be an AnyDataset or StoreDataset.")


def filter_identity(
    dataset: FilterBase,
    *,
    input_id: str | None = None,
) -> dict[str, Any]:
    universe_id = dataset_universe_id(dataset)
    if universe_id is not None:
        return _with_input_id(
            {
                "kind": "universe",
                "universe_id": universe_id,
            },
            input_id,
        )
    if not isinstance(dataset, (AnyDataset, StoreDataset)):
        if input_id is None:
            raise ValueError(
                "input_id is required to identify a logical map-style dataset."
            )
        return {
            "kind": "logical",
            "type": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
            "input_id": input_id,
        }
    spec = filter_spec(dataset)
    identity = {
        "kind": "physical",
        "type": f"{type(dataset).__module__}.{type(dataset).__qualname__}",
        "spec_id": spec.id,
        "spec": spec.to_dict(),
    }
    provenance = _store_provenance(dataset, spec)
    if provenance:
        identity["provenance"] = dict(provenance)
    selection = _store_selection(dataset)
    if selection is not None:
        identity["views"] = selection
    return _with_input_id(identity, input_id)


def dataset_universe_id(dataset: object) -> str | None:
    identity = getattr(dataset, "universe_id", None)
    if not callable(identity):
        return None
    value = identity()
    if value is None:
        return None
    if not isinstance(value, str) or not value:
        raise ValueError("universe_id() must return a non-empty string or None.")
    return value


def _store_provenance(
    dataset: FilterBase,
    spec: Spec,
) -> Mapping[str, str]:
    if isinstance(dataset, StoreDataset):
        if dataset.manifest.schema_version != STORE_SCHEMA_VERSION:
            raise ValueError(
                f"Store schema_version {dataset.manifest.schema_version} is legacy "
                "and lacks provenance. Rematerialize the store to schema_version 3 "
                "before using it as the basis for cache-sensitive derived data."
            )
        return dataset.manifest.provenance
    if isinstance(dataset, AnyDataset) and spec.source == Source.STORE:
        return read_store_manifest(
            spec.path,
            legacy_policy="reject",
        ).provenance
    return {}


def _store_selection(dataset: FilterBase) -> list[list[str]] | None:
    if isinstance(dataset, StoreDataset):
        views = tuple(dataset.views)
    elif isinstance(dataset, AnyDataset) and dataset.spec.source == Source.STORE:
        if dataset.selected_store_views is None:
            return None
        views = dataset.selected_store_views
    else:
        return None
    return [[role.value, modality.value, view.value] for role, modality, view in views]


def metadata(
    identity: Mapping[str, Any],
    base_count: int,
    rule: _Rule,
) -> dict[str, Any]:
    output = {
        "schema_version": 5,
        "base": {
            "identity": dict(identity),
            "identity_id": filter_identity_key(identity),
            "sample_count": base_count,
        },
        "rule": rule_identity(
            rule.name,
            rule.rule_id,
            rule.version,
            rule.content_id,
        ),
    }
    if identity.get("kind") == "physical":
        output["base"]["spec_id"] = identity["spec_id"]
    else:
        output["base"]["view"] = dict(identity)
    return output


def filter_path(
    rule: _Rule,
    identity: Mapping[str, Any],
) -> Path:
    return (
        anydataset_home()
        / "cache"
        / "filters"
        / filter_identity_key(identity)
        / rule_cache_key(
            rule.name,
            rule.rule_id,
            rule.version,
            rule.content_id,
        )
    )


def filter_lock_path(
    rule: _Rule,
    identity: Mapping[str, Any],
) -> Path:
    return filter_generation_lock_path(filter_path(rule, identity))


def filter_identity_key(identity: Mapping[str, Any]) -> str:
    payload = json.dumps(identity, sort_keys=True, separators=(",", ":")).encode(
        "utf-8"
    )
    return hashlib.sha256(payload).hexdigest()[:16]


def _with_input_id(
    identity: dict[str, Any],
    input_id: str | None,
) -> dict[str, Any]:
    if input_id is not None:
        identity["input_id"] = input_id
    return identity
