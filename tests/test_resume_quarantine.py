"""Growing-input staging drift: input-side quarantine, provider-side raise."""
from __future__ import annotations

import json
from pathlib import Path

from anydataset.store.materialize.resume import prepare_materializer_resume_dir


def _metadata(input_count: int, provider: str = "p1") -> dict[str, object]:
    return {
        "schema_version": 9,
        "materializer": {"mode": "segment", "dataset_id": "d", "permissions": None},
        "input": {"factory": "f", "semantic_id": "sid", "sample_count": input_count},
        "provider": {"factory": "pf", "semantic_id": provider},
    }


def test_input_drift_quarantines_instead_of_raising(tmp_path: Path) -> None:
    output_dir = tmp_path / "store"
    output_dir.mkdir()
    first = prepare_materializer_resume_dir(
        output_dir, metadata=_metadata(100), allow_input_growth=True
    )
    (first / "resume.json").write_text(json.dumps(_metadata(100)))
    # Reopen after interruption with a grown input snapshot: must not raise.
    second = prepare_materializer_resume_dir(
        output_dir, metadata=_metadata(140), allow_input_growth=True
    )
    stored = json.loads((second / "resume.json").read_text())
    assert stored["input"]["sample_count"] == 140


def test_provider_drift_still_raises(tmp_path: Path) -> None:
    output_dir = tmp_path / "store2"
    output_dir.mkdir()
    first = prepare_materializer_resume_dir(
        output_dir, metadata=_metadata(100), allow_input_growth=True
    )
    (first / "resume.json").write_text(json.dumps(_metadata(100)))
    try:
        prepare_materializer_resume_dir(
            output_dir, metadata=_metadata(100, provider="p2"),
            allow_input_growth=True,
        )
    except ValueError as error:
        assert "provider identity" in str(error)
    else:
        raise AssertionError("provider drift must keep raising")
