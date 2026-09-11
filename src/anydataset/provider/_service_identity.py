"""Stable semantic identity for an out-of-process provider service."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderServiceDescriptor:
    """Identify provider semantics independently from service placement.

    ``provider_id`` must change whenever model, model revision, preprocessing,
    or output semantics change.  Transport-only settings such as address,
    device, authentication, and timeout do not belong in this descriptor.
    """

    provider_id: str

    def __post_init__(self) -> None:
        if not isinstance(self.provider_id, str):
            raise TypeError("provider_id must be a string.")
        if not self.provider_id:
            raise ValueError("provider_id must not be empty.")


def validate_descriptor(
    descriptor: ProviderServiceDescriptor | None,
) -> None:
    if descriptor is not None and not isinstance(
        descriptor,
        ProviderServiceDescriptor,
    ):
        raise TypeError("descriptor must be a ProviderServiceDescriptor or None.")


__all__ = ["ProviderServiceDescriptor"]
