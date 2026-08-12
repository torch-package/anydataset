from __future__ import annotations

from pathlib import Path

import pytest

from anydataset.store import MaterializedViewBinding, ViewMaterializationOptions
from anydataset.types import AudioReq, AudioView, Modality, Role


def _dataset_factory():
    raise AssertionError("binding construction must not open the dataset")


def _provider_factory(_device: str):
    raise AssertionError("binding construction must not load the provider")


def _binding(tmp_path: Path) -> MaterializedViewBinding:
    return MaterializedViewBinding(
        output_dir=tmp_path / "tokens",
        staging_dir=tmp_path / "staging",
        split="train",
        dataset_id="binding-dataset-v1",
        dataset_factory=_dataset_factory,
        provider_factory=_provider_factory,
        input_id="binding-input-v1",
        provider_id="binding-provider-v1",
        output=AudioView.DAC,
        schema={(Role.DEFAULT, Modality.AUDIO): AudioReq(views=(AudioView.DAC,))},
    )


def test_binding_constructs_fresh_materializers_without_opening_dependencies(
    tmp_path: Path,
) -> None:
    binding = _binding(tmp_path)
    options = ViewMaterializationOptions(batch_size=4, fragment_samples=16)

    first = binding.materializer(options)
    second = binding.materializer(options)

    assert first is not second
    assert first.output_dir == tmp_path / "tokens"
    assert first.staging_dir == tmp_path / "staging"
    assert first.batch_size == 4
    assert first.fragment_samples == 16
    assert first.provider_id == "binding-provider-v1"


def test_binding_validates_factories_and_options(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="dataset_factory"):
        MaterializedViewBinding(
            output_dir=tmp_path,
            dataset_factory=None,  # type: ignore[arg-type]
            provider_factory=_provider_factory,
            input_id="binding-input-v1",
            provider_id="binding-provider-v1",
            output=AudioView.DAC,
            schema={(Role.DEFAULT, Modality.AUDIO): AudioReq(views=(AudioView.DAC,))},
        )

    binding = _binding(tmp_path)
    with pytest.raises(TypeError, match="options"):
        binding.materializer(object())  # type: ignore[arg-type]
