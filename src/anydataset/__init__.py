from ._version import __version__
from .cache import anydataset_home
from .dataset.abc import AnyDataset, IterableAnyDataset
from .dataset.source.registry import register_source
from .filter import FilterRule
from .types import Lang, Preset, Source, Spec, remap_lang
from .resolver import resolve_dataset
from .translation import (
    MachineTranslation,
    TranslationBranch,
    TranslationSource,
    machine_translation,
)

__all__ = [
    "AnyDataset",
    "FilterRule",
    "IterableAnyDataset",
    "Lang",
    "MachineTranslation",
    "Preset",
    "Source",
    "Spec",
    "TranslationBranch",
    "TranslationSource",
    "__version__",
    "anydataset_home",
    "machine_translation",
    "register_source",
    "remap_lang",
    "resolve_dataset",
]
