"""Stable logical identities shared by online and canonical store datasets."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass
from typing import Any

from ..types.item import Modality, Role, View

_REQUIRED_PROVENANCE = ("input_id", "provider_id", "output_id")
_IGNORABLE_MATERIALIZED_IDENTITY_KEYS = frozenset(
    {"dataset_id", "split", "input_id", "provider_id"}
)


@dataclass(frozen=True)
class MaterializedIdentityMismatch:
    """One inspectable field difference in a materialized-store identity."""

    key: str
    expected: object
    observed: object


def normalize_identity_ignore_keys(value: Collection[str]) -> frozenset[str]:
    """Validate explicit materialized identity fields ignored by readers."""

    if isinstance(value, (str, bytes, bytearray)) or not isinstance(
        value,
        Collection,
    ):
        raise TypeError("identity_ignore_keys must be a collection of strings.")
    if any(not isinstance(key, str) or not key for key in value):
        raise ValueError("identity_ignore_keys must contain non-empty strings.")
    unsupported = set(value) - _IGNORABLE_MATERIALIZED_IDENTITY_KEYS
    if unsupported:
        expected = ", ".join(sorted(_IGNORABLE_MATERIALIZED_IDENTITY_KEYS))
        raise ValueError(
            f"unsupported materialized identity ignore key {min(unsupported)!r}; "
            f"expected one of: {expected}."
        )
    return frozenset(value)


def materialized_identity_mismatches(
    *,
    expected_dataset_id: str,
    observed_dataset_id: str,
    expected_split: str | None,
    observed_split: str | None,
    expected_provenance: Mapping[str, str],
    observed_provenance: Mapping[str, str],
    ignore_keys: Collection[str] = (),
) -> tuple[MaterializedIdentityMismatch, ...]:
    """Return non-ignored identity differences in deterministic field order."""

    ignored = normalize_identity_ignore_keys(ignore_keys)
    fields: tuple[tuple[str, Any, Any], ...] = (
        ("dataset_id", expected_dataset_id, observed_dataset_id),
        ("split", expected_split, observed_split),
        *(
            (
                key,
                expected_provenance.get(key),
                observed_provenance.get(key),
            )
            for key in _REQUIRED_PROVENANCE
        ),
    )
    return tuple(
        MaterializedIdentityMismatch(key, expected, observed)
        for key, expected, observed in fields
        if key not in ignored and expected != observed
    )


def materialized_identity_error(
    context: str,
    mismatches: Collection[MaterializedIdentityMismatch],
) -> str:
    """Format an identity failure with concrete expected and observed fields."""

    values = tuple(mismatches)
    if not values:
        raise ValueError("materialized identity error requires at least one mismatch.")
    keys = {item.key for item in values}
    if keys <= set(_REQUIRED_PROVENANCE):
        label = "provenance"
    else:
        label = values[0].key if len(values) == 1 else "identity"
    details = "; ".join(
        f"{item.key} expected {item.expected!r}, observed {item.observed!r}"
        for item in values
    )
    return f"{context} {label} does not match: {details}."


def materialized_catalog_id(
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    views: Iterable[tuple[Role, Modality, View]],
) -> str | None:
    """Identify one append-only materialization lineage without its watermark."""

    if any(not provenance.get(key) for key in _REQUIRED_PROVENANCE):
        return None
    payload = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "split": split,
        "provenance": {key: provenance[key] for key in sorted(provenance)},
        "views": [
            [role.value, modality.value, view.value] for role, modality, view in views
        ],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"materialized-catalog-v1:{hashlib.sha256(encoded).hexdigest()}"


def materialized_universe_id(
    dataset_id: str,
    split: str | None,
    provenance: Mapping[str, str],
    sample_count: int,
    views: Iterable[tuple[Role, Modality, View]],
) -> str | None:
    """Identify one complete derived universe across online and ready paths."""

    if any(not provenance.get(key) for key in _REQUIRED_PROVENANCE):
        return None
    payload = {
        "schema_version": 1,
        "dataset_id": dataset_id,
        "split": split,
        "provenance": {key: provenance[key] for key in sorted(provenance)},
        "sample_count": sample_count,
        "views": [
            [role.value, modality.value, view.value] for role, modality, view in views
        ],
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"materialized-v1:{hashlib.sha256(encoded).hexdigest()}"


__all__ = ["materialized_catalog_id", "materialized_universe_id"]
