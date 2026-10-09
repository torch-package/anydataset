from __future__ import annotations

import json
import os
import time
from collections.abc import Mapping
from pathlib import Path

from ..._runtime.logging import write_warning
from ..._io.permissions import make_directory
from ..._runtime.resume import (
    cleanup_resume_dir,
    cleanup_resume_path,
    prepare_resume_dir,
    quarantine_resume_dir,
    resume_dir,
)
from ..jsonio import read_json, write_json


class _InvalidResumeMetadata(ValueError):
    """Resume metadata cannot be normalized into the current mapping shape."""


def prepare_materializer_resume_dir(
    output_dir: str | Path,
    metadata: Mapping[str, object],
    *,
    staging_dir: str | Path | None = None,
    allow_input_growth: bool = False,
    allow_output_contents: bool = False,
) -> Path:
    path = materializer_fragments_dir(output_dir, staging_dir=staging_dir)
    expected = dict(metadata)
    if staging_dir is not None and not allow_output_contents:
        _validate_output_target(output_dir)
    stored = None
    invalid_stored = False
    if path.exists():
        try:
            stored = stored_resume_metadata(path)
        except _InvalidResumeMetadata:
            # A malformed resume record is disposable state; quarantine it below.
            # Operational errors must escape so a permissions or I/O failure is not
            # silently converted into a fresh materialization.
            stored = None
            invalid_stored = True
    compatible_growth = (
        allow_input_growth
        and stored is not None
        and _input_count_drift(stored, expected) in (0, 1)
    )
    incompatible = path.exists() and (invalid_stored or stored != expected)
    if incompatible and not compatible_growth:
        if (
            not invalid_stored
            and stored is not None
            and _permissions_changed(stored, expected)
        ):
            raise ValueError(
                "Materializer permissions do not match the existing resume state."
            )
        if (
            not invalid_stored
            and stored is not None
            and allow_input_growth
            and stored.get("provider") != expected.get("provider")
        ):
            raise ValueError(
                "Materializer provider identity does not match the existing "
                "growing-input staging state."
            )
        if (
            not invalid_stored
            and stored is not None
            and allow_input_growth
            and _input_count_drift(stored, expected) == -1
        ):
            raise ValueError(
                "Materializer input snapshot shrank below the existing "
                "growing-input staging state."
            )
        # Remaining growing-input drift is forward growth of the source snapshot
        # between an interrupted run and its reopen. That is
        # recoverable: the committed catalog is the source of truth and the
        # uncommitted staged batches are redone, so quarantine the stale
        # staging below instead of failing the whole campaign reopen.
        stale = _quarantine_materializer_dir(
            output_dir,
            staging_dir=staging_dir,
        )
        write_warning(
            "materializer",
            "Quarantined incompatible resume directory "
            f"at {stale}; remove it after confirming it is no longer needed.",
            event="materializer_resume_quarantined",
            fields={
                "output_dir": Path(output_dir).expanduser(),
                "resume_dir": path,
                "quarantine_dir": stale,
            },
        )
    if staging_dir is None and not allow_output_contents:
        path = prepare_resume_dir(output_dir, "fragments")
    else:
        make_directory(path, parents=True, exist_ok=True)
    write_json(path / "resume.json", expected)
    return path


def _permissions_changed(
    stored: Mapping[str, object],
    expected: Mapping[str, object],
) -> bool:
    stored_materializer = stored.get("materializer")
    expected_materializer = expected.get("materializer")
    if not isinstance(stored_materializer, Mapping) or not isinstance(
        expected_materializer,
        Mapping,
    ):
        return False
    if "permissions" not in stored_materializer:
        return False
    return stored_materializer.get("permissions") != expected_materializer.get(
        "permissions"
    )


def _input_count_drift(
    stored: Mapping[str, object],
    expected: Mapping[str, object],
) -> int | None:
    """Signed input sample-count drift when all other resume metadata matches."""
    stored_copy = dict(stored)
    expected_copy = dict(expected)
    stored_input = stored_copy.get("input")
    expected_input = expected_copy.get("input")
    if not isinstance(stored_input, Mapping) or not isinstance(expected_input, Mapping):
        return None
    stored_input_copy = dict(stored_input)
    expected_input_copy = dict(expected_input)
    stored_count = stored_input_copy.pop("sample_count", None)
    expected_count = expected_input_copy.pop("sample_count", None)
    stored_copy["input"] = stored_input_copy
    expected_copy["input"] = expected_input_copy
    if (
        type(stored_count) is not int
        or type(expected_count) is not int
        or stored_copy != expected_copy
    ):
        return None
    if stored_count < expected_count:
        return 1
    if stored_count > expected_count:
        return -1
    return 0


def materializer_fragments_dir(
    output_dir: str | Path,
    *,
    staging_dir: str | Path | None = None,
) -> Path:
    if staging_dir is None:
        return resume_dir(output_dir, "fragments")
    return Path(staging_dir).expanduser()


def cleanup_materializer_resume_dir(
    output_dir: str | Path,
    *,
    staging_dir: str | Path | None = None,
) -> None:
    if staging_dir is None:
        cleanup_resume_dir(output_dir)
        return
    path = Path(staging_dir).expanduser()
    if not path.exists():
        return
    if not path.is_dir():
        raise ValueError(f"Materializer staging path is not a directory: {path}")
    cleanup_resume_path(path)


def stored_resume_metadata(path: Path) -> Mapping[str, object] | None:
    metadata_path = path / "resume.json"
    if not metadata_path.is_file():
        return None
    try:
        data = read_json(metadata_path)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise _InvalidResumeMetadata(
            "Materializer resume metadata is not valid UTF-8 JSON."
        ) from exc
    if not isinstance(data, Mapping):
        raise _InvalidResumeMetadata("Materializer resume metadata must be a mapping.")
    return data


def _quarantine_materializer_dir(
    output_dir: str | Path,
    *,
    staging_dir: str | Path | None,
) -> Path | None:
    if staging_dir is None:
        return quarantine_resume_dir(output_dir)
    path = Path(staging_dir).expanduser()
    if not path.exists():
        return None
    suffix = f"{time.time_ns()}-{os.getpid()}"
    stale = path.with_name(f".{path.name}.stale-{suffix}")
    path.replace(stale)
    return stale


def _validate_output_target(output_dir: str | Path) -> None:
    output = Path(output_dir).expanduser()
    if not output.exists():
        make_directory(output.parent, parents=True, exist_ok=True)
        return
    if not output.is_dir():
        raise ValueError(f"Target path exists and is not a directory: {output}")
    if any(output.iterdir()):
        raise ValueError(f"Target directory must be empty: {output}")


def materializer_lock_path(output_dir: str | Path) -> Path:
    output = Path(output_dir).expanduser()
    return output.parent / f".{output.name}.materialize.lock"
