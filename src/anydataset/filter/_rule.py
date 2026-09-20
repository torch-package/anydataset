from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Sequence
from enum import Enum

from .types import FilterLabel


def label(value: FilterLabel) -> str:
    if isinstance(value, bool):
        return "accept" if value else "reject"
    if isinstance(value, Enum):
        enum_value = value.value
        output = enum_value if isinstance(enum_value, str) else value.name
        return validate_label(str(output))
    if isinstance(value, str):
        return validate_label(value)
    raise TypeError("filter predicate must return bool, str, or Enum.")


def validate_label(value: str) -> str:
    if value == "":
        raise ValueError("filter label must not be empty.")
    return value


def unique_labels(labels: Iterable[str]) -> tuple[str, ...]:
    output: list[str] = []
    seen: set[str] = set()
    for value in labels:
        if value not in seen:
            seen.add(value)
            output.append(value)
    return tuple(output)


def normalized_labels(labels: FilterLabel | Sequence[FilterLabel]) -> tuple[str, ...]:
    if isinstance(labels, (bool, str, Enum)):
        values = (labels,)
    else:
        values = tuple(labels)
    if not values:
        raise ValueError("labels must not be empty.")
    return unique_labels(label(value) for value in values)


def rule_cache_key(
    name: str,
    rule_id: str | None = None,
    version: str | None = None,
    content_id: str | None = None,
    oom_reject_limit: int | None = None,
) -> str:
    """Return the stable key for a rule's declared semantic identity."""

    identity = rule_identity(name, rule_id, version, content_id, oom_reject_limit)
    if identity == {"name": name}:
        return hashlib.sha256(name.encode("utf-8")).hexdigest()[:16]

    payload = json.dumps(
        identity,
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:16]


def rule_identity(
    name: str,
    rule_id: str | None = None,
    version: str | None = None,
    content_id: str | None = None,
    oom_reject_limit: int | None = None,
) -> dict[str, str | int]:
    """Return the persisted metadata identity for a rule."""

    normalized_id = name if rule_id is None else rule_id
    identity: dict[str, str | int] = {"name": name}
    if normalized_id != name:
        identity["rule_id"] = normalized_id
    if version is not None:
        identity["version"] = version
    if content_id is not None:
        identity["content_id"] = content_id
    if oom_reject_limit is not None:
        identity["oom_reject_limit"] = oom_reject_limit
    return identity


def selection_id(
    name: str,
    rule_id: str | None,
    version: str | None,
    content_id: str | None,
    *,
    input_id: str,
    labels: Sequence[str],
    oom_reject_limit: int | None = None,
) -> str:
    """Return one stable identity for a terminal filter selection."""

    if not isinstance(input_id, str):
        raise TypeError("input_id must be a string.")
    if not input_id:
        raise ValueError("input_id must not be empty.")
    normalized = tuple(sorted(set(labels)))
    if not normalized or any(
        not isinstance(label, str) or not label for label in normalized
    ):
        raise ValueError("labels must contain non-empty strings.")
    payload = json.dumps(
        {
            "schema": "anydataset-filter-selection-v1",
            "input_id": input_id,
            "rule": rule_identity(name, rule_id, version, content_id, oom_reject_limit),
            "labels": normalized,
        },
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return f"filter-selection-v1:{hashlib.sha256(payload).hexdigest()}"


def label_file_id(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()
