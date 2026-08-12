"""Batch provider helpers for materialization.

The module batches samples, validates batched provider outputs, and retries
CUDA out-of-memory batches by splitting them into smaller calls.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Iterator, Mapping, Sequence
from typing import Any

from ..._runtime.oom import OomCallback, iter_resilient_batch_outputs
from ...dataset.collate import SchemaBatch, collate_fn
from ...types.item import Item, Modality, Requirement, Role, Sample
from ...view import BatchOutput
from .modality import modality_inputs, role_items, with_modality_view
from .types import (
    BatchModalityProviderLike,
    BatchProviderLike,
    BatchViewProviderLike,
    output_modality,
)
from .view import with_view


def sample_index_batches(
    samples: Iterable[tuple[int, Sample]],
    batch_size: int,
) -> Iterator[tuple[tuple[int, Sample], ...]]:
    batch: list[tuple[int, Sample]] = []
    for sample in samples:
        batch.append(sample)
        if len(batch) == batch_size:
            yield tuple(batch)
            batch = []
    if batch:
        yield tuple(batch)


def with_resilient_batch_provider(
    samples: Sequence[Sample],
    call: Callable[[Sequence[Sample]], Sequence[Sample]],
    *,
    on_oom: OomCallback | None = None,
) -> Iterator[Sample]:
    yield from iter_resilient_batch_outputs(samples, call, on_oom=on_oom)


def with_batch_view_provider(
    samples: Sequence[Sample],
    provider: BatchViewProviderLike,
) -> Iterator[Sample]:
    output = provider.output
    modality = output_modality(output)
    refs = _batch_view_refs(samples, modality)
    outputs: list[dict[tuple[Role, Modality], Item]] = [{} for _ in samples]
    if refs:
        schema = {ref: _input_requirement(samples, ref) for ref in refs}
        batch = collate_fn(schema)(samples)
        values_by_ref = _ref_batch_outputs(
            _call_batch(provider, batch),
            refs,
            len(samples),
            provider_kind="view",
        )
    else:
        values_by_ref = {}
    for ref, values in values_by_ref.items():
        validate_batch_outputs(values, len(samples))
        for index, (sample, value) in enumerate(zip(samples, values, strict=True)):
            outputs[index][ref] = with_view(sample[ref], output, value)
    yield from outputs


def with_batch_modality_provider(
    samples: Sequence[Sample],
    provider: BatchModalityProviderLike,
    *,
    selected_roles: Collection[Role] | None = None,
) -> Iterator[Sample]:
    output = provider.output
    out_modality = output_modality(output)
    reference_role = getattr(provider, "reference_role", None)
    roles = _batch_modality_input_roles(
        samples,
        out_modality,
        reference_role,
        selected_roles=selected_roles,
    )
    outputs: list[dict[tuple[Role, Modality], Item]] = [{} for _ in samples]
    input_refs = {
        role: _batch_modality_input_ref(samples, role, out_modality)
        for role in roles
    }
    if input_refs:
        schema_refs = tuple(input_refs.values()) + _reference_refs(
            reference_role,
            out_modality,
        )
        schema = {ref: _input_requirement(samples, ref) for ref in schema_refs}
        batch = collate_fn(schema)(samples)
        values_by_ref = _ref_batch_outputs(
            _call_batch(provider, batch),
            tuple(input_refs.values()),
            len(samples),
            provider_kind="modality",
        )
    else:
        values_by_ref = {}
    for role, input_ref in input_refs.items():
        values = values_by_ref[input_ref]
        ref = (role, out_modality)
        for index, value in enumerate(values):
            outputs[index][ref] = with_modality_view(output, value)
    yield from outputs


def _batch_view_refs(
    samples: Sequence[Sample],
    modality: Modality,
) -> tuple[tuple[Role, Modality], ...]:
    if not samples:
        return ()
    refs = _sorted_refs(ref for ref in samples[0] if ref[1] is modality)
    for sample in samples:
        if _sorted_refs(ref for ref in sample if ref[1] is modality) != refs:
            raise ValueError("Batch samples must share provider input references.")
    return refs


def _batch_modality_input_roles(
    samples: Sequence[Sample],
    output: Modality,
    reference_role: Role | None,
    *,
    selected_roles: Collection[Role] | None = None,
) -> tuple[Role, ...]:
    if not samples:
        return ()
    roles = tuple(
        sorted(
            (
                role
                for role, _ in modality_inputs(
                    role_items(samples[0]),
                    output,
                    reference_role,
                    selected_roles=selected_roles,
                )
            ),
            key=lambda role: role.value,
        )
    )
    for sample in samples:
        sample_roles = tuple(
            sorted(
                (
                    role
                    for role, _ in modality_inputs(
                        role_items(sample),
                        output,
                        reference_role,
                        selected_roles=selected_roles,
                    )
                ),
                key=lambda role: role.value,
            )
        )
        if sample_roles != roles:
            raise ValueError("Batch samples must share modality provider input roles.")
    return roles


def _batch_modality_input_ref(
    samples: Sequence[Sample],
    role: Role,
    output: Modality,
) -> tuple[Role, Modality]:
    refs: list[tuple[Role, Modality]] = []
    for sample in samples:
        inputs = tuple(
            (ref_role, modality)
            for ref_role, modality in sample
            if ref_role is role and modality is not output
        )
        if len(inputs) != 1:
            names = ", ".join(sorted(modality.value for _, modality in inputs))
            raise ValueError(
                f"Role {role.value!r} needs exactly one input modality when "
                f"materializing {output.value!r}; got {names or 'none'}."
            )
        refs.append(inputs[0])
    ref = refs[0]
    if any(value != ref for value in refs):
        raise ValueError("Batch samples must share modality provider input references.")
    return ref


def _reference_refs(
    reference_role: Role | None,
    output: Modality,
) -> tuple[tuple[Role, Modality], ...]:
    if reference_role is None:
        return ()
    return ((reference_role, output),)


def _input_requirement(
    samples: Sequence[Sample],
    ref: tuple[Role, Modality],
) -> Requirement:
    views: set[Any] = set()
    meta: set[Any] = set()
    for sample in samples:
        sample_item = sample[ref]
        views.update(sample_item.views)
        meta.update(sample_item.meta)

    return ref[1].requirement(views, meta)


def _sorted_refs(
    refs: Iterable[tuple[Role, Modality]],
) -> tuple[tuple[Role, Modality], ...]:
    return tuple(sorted(refs, key=lambda ref: (ref[0].value, ref[1].value)))


def _call_batch(
    provider: BatchProviderLike,
    batch: SchemaBatch,
) -> BatchOutput:
    try:
        call_batch = provider.call_batch
    except AttributeError as exc:
        raise TypeError("batch_size > 1 requires provider.call_batch().") from exc
    return call_batch(batch)


def _ref_batch_outputs(
    values: Sequence[Any] | Mapping[tuple[Role, Modality], Sequence[Any]],
    refs: Sequence[tuple[Role, Modality]],
    sample_count: int,
    *,
    provider_kind: str,
) -> Mapping[tuple[Role, Modality], Sequence[Any]]:
    if len(refs) == 1 and not isinstance(values, Mapping):
        _validate_ref_outputs(
            values,
            refs[0],
            sample_count,
            provider_kind=provider_kind,
        )
        return {refs[0]: values}
    if not isinstance(values, Mapping):
        raise TypeError(
            f"Batch {provider_kind} providers with multiple input references must return "
            "a mapping from reference to outputs."
        )

    for ref in values:
        _validate_ref(ref, provider_kind=provider_kind)
    expected = set(refs)
    actual = set(values)
    if actual != expected:
        missing = ", ".join(_ref_name(ref) for ref in sorted(expected - actual))
        extra = ", ".join(_ref_name(ref) for ref in sorted(actual - expected))
        details = []
        if missing:
            details.append(f"missing {missing}")
        if extra:
            details.append(f"unexpected {extra}")
        raise ValueError(
            f"Batch {provider_kind} provider returned outputs for the wrong references"
            f" ({'; '.join(details)})."
        )

    for ref, outputs in values.items():
        _validate_ref_outputs(
            outputs,
            ref,
            sample_count,
            provider_kind=provider_kind,
        )
    return values


def _validate_ref(ref: object, *, provider_kind: str) -> None:
    if (
        not isinstance(ref, tuple)
        or len(ref) != 2
        or not isinstance(ref[0], Role)
        or not isinstance(ref[1], Modality)
    ):
        raise TypeError(
            f"Batch {provider_kind} provider reference keys must be "
            "(Role, Modality) tuples."
        )


def _validate_ref_outputs(
    outputs: object,
    ref: tuple[Role, Modality],
    sample_count: int,
    *,
    provider_kind: str,
) -> None:
    if (
        isinstance(outputs, (str, bytes, bytearray, Mapping))
        or not isinstance(outputs, Sequence)
    ):
        raise TypeError(
            f"Batch {provider_kind} provider outputs for {_ref_name(ref)} "
            "must be a non-string sequence."
        )
    validate_batch_outputs(outputs, sample_count)


def _ref_name(ref: tuple[Role, Modality]) -> str:
    role, modality = ref
    return f"({role.value}, {modality.value})"


def validate_batch_outputs(values: Sequence[Any], expected: int) -> None:
    if len(values) != expected:
        raise ValueError(
            f"Batch provider returned {len(values)} outputs for {expected} samples."
        )
