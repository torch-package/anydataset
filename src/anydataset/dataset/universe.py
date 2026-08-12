"""Stable complete sample spaces and their identity extension protocols."""

from ._identity import IndexIdentity, SampleIdentity, UniverseIdentity
from .view import DatasetUniverse

__all__ = [
    "DatasetUniverse",
    "IndexIdentity",
    "SampleIdentity",
    "UniverseIdentity",
]
