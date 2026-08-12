"""Process-aware lifecycle resources owned by store readers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Protocol


class LifecycleResource(Protocol):
    def close(self) -> None: ...


class ResourceStack:
    """Mutable ownership stack suitable for frozen reader dataclasses."""

    def __init__(self, resources: Iterable[LifecycleResource] = ()) -> None:
        self._resources = list(resources)

    def add(self, resource: LifecycleResource) -> None:
        if not callable(getattr(resource, "close", None)):
            raise TypeError("reader lifecycle resources must provide close().")
        self._resources.append(resource)

    def ensure_active(self) -> None:
        for resource in self._resources:
            ensure = getattr(resource, "ensure_active", None)
            if callable(ensure):
                ensure()

    def close(self) -> None:
        errors: list[BaseException] = []
        for resource in reversed(self._resources):
            try:
                resource.close()
            except BaseException as exc:
                errors.append(exc)
        if errors:
            raise errors[0]

    def __getstate__(self) -> dict[str, Any]:
        return {"resources": tuple(self._resources)}

    def __setstate__(self, state: object) -> None:
        if not isinstance(state, dict) or set(state) != {"resources"}:
            raise TypeError("Invalid ResourceStack pickle state.")
        resources = state["resources"]
        if not isinstance(resources, tuple):
            raise TypeError("ResourceStack pickle resources must be a tuple.")
        self.__init__(resources)


__all__ = ["LifecycleResource", "ResourceStack"]
