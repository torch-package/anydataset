"""Stable complete sample spaces and their identity extension protocols."""

from ._identity import (
    BatchSampleIdentity,
    IndexIdentity,
    SampleIdentity,
    UniverseIdentity,
)
from .view import DatasetUniverse

__all__ = [
    "DatasetUniverse",
    "BatchSampleIdentity",
    "IndexIdentity",
    "SampleIdentity",
    "UniverseIdentity",
]
