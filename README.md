# anydataset

[简体中文](README.zh-CN.md)

`anydataset` is a small PyTorch dataset layer for mapping different physical
sources into one canonical `Sample` shape:

```python
Sample = Mapping[tuple[Role, Modality], AudioItem | ImageItem | TextItem]
```

The source layer only prepares and iterates raw rows. Presets decide how those
rows are parsed into canonical samples.

Public import paths and private implementation boundaries are documented in
[Public API Boundaries](docs/public_api.md).
For a task-oriented map of each public module and its smallest useful call,
see [Modules and usage](docs/modules.md).

## Install

```bash
pip install anydataset
```

For Hugging Face datasets or audio file loading:

```bash
pip install 'anydataset[huggingface,audio]'
```

For local development:

```bash
pip install -e '.[huggingface,audio,dev]'
```

Model-backed providers are optional. Install the
matching extra before using them: `anytrain[longcat]` for `LongCatProvider`,
`anytrain[speech]` for `WhisperASRProvider` and the default speech-quality
evaluator, `anydataset[text]` for `TextAcceptability` and `ChineseGEC`, or
`anytrain[moss-tts]` plus `anydataset[audio]` for `MossTTSProvider`.
`CosyVoiceTTSProvider` and `PairedCosyVoiceTTSProvider` require AnyTrain plus an
importable official CosyVoice checkout with its Matcha-TTS submodule.
`SourceReferenceTTSProvider` is the model-neutral complete-sample wrapper for
source-first synthesis: its backend hooks own model-specific source generation
and source-conditioned target generation.

## Quick start

Use `AnyDataset.preset()` when a built-in dataset already knows both its source
and parser. Built-in presets are all map-style: `AISHELL_1`, `AISHELL_3`,
`MNIST`, `CIFAR10`, `FSD50K`, `COMMON_VOICE`, `COVOST2`, `CVSS_T`, `EMILIA`,
`FLEURS`, `GIGASPEECH`, `HIFITTS2`, `LIBRISPEECH_ASR`, `LIBRITTS`,
`LJ_SPEECH`, `ESC50`, `NSYNTH`, `SEED_TTS`, `TEDLIUM`, `UNIST`, `VCTK`,
`VOXPOPULI`, `WENETSPEECH`, `WENETSPEECH4TTS`, `YODAS`, and `WMT19`.
Built-in presets are not exposed on `IterableAnyDataset`; use it only for custom
sources that are truly stream-only. Emilia also provides the explicit typed
`Emilia(...).streaming()` view while keeping `Emilia(...)` map-style. Both constructors accept `transforms=...`
for item-level transforms after parsing.

```python
from anydataset import AnyDataset
from anydataset.types import Modality, Role

dataset = AnyDataset.preset("fleurs", split="validation")
sample = dataset[0]

audio = sample[Role.DEFAULT, Modality.AUDIO]
waveform, sample_rate = audio.waveform()
```

Canonical waveform row mappings also set `AudioMeta.DURATION` from the decoded
time dimension and sample rate. Empty or otherwise non-positive waveform
durations fail at the row-mapping boundary.

For bounded YODAS source selection, `YODAS(archive="en000/00000000",
revision="<exact 40-character commit SHA>")` selects one audio archive without
catalog enumeration. `archive` is mutually exclusive with language/subset/caption
selectors; malformed IDs and mutable revisions fail at construction. Well-formed
unknown IDs fail on source preparation. The constructor stays lazy and does not
download captions or duration sidecars. This bounds file selection, **not cache
bytes**: ordinary HF download/Arrow caches are outside VirtualDisk's slot quota.
For disposable preparation, use [VirtualDisk staging](docs/virtual_disk.md#leased-physical-source-preparation)
and `stage.prepare(dataset)` to contain download/Arrow caches in the existing
prefetch lease and reclaim them before publication. Its phase-boundary checks
remain logical quotas, not a write-time filesystem limit.

A quick dataflow example: define a schema, plan cost-aware dynamic batches, and
collate them into a `SchemaBatch`:

```python
from anydataset import AnyDataset, CostContext, CostManifest, ManifestCostSource
from anydataset import anydataset_cost_home
from anydataset.dataset import SchemaBatch, collate_fn
from anydataset.types import AudioReq, AudioView, Modality, Role

dataset = AnyDataset.preset("fleurs", split="train")
# Start anydataset-cost-producer separately with this manifest and context.
manifest = CostManifest(
    anydataset_cost_home() / "fleurs-frames-v1",
    CostContext("frames-v1", universe_id="fleurs-train-revision"),
)
cost_reader = ManifestCostSource(manifest, dataset.sample_id)
dataloader = (
    dataset.loading("cost_aware")
    .costs(cost_reader, max_batch_memory=64_000)
    .batching(shuffle=True)
    .runtime(
        collate_fn=collate_fn(
            {
                (Role.DEFAULT, Modality.AUDIO): AudioReq(
                    views=frozenset({AudioView.WAVEFORM}),
                )
            }
        ),
        num_workers=4,
    )
    .build()
)
batch: SchemaBatch = next(iter(dataloader))
```

Explicit costs must be read-only `CostSource` readers. Callbacks, sequences and
iterables are rejected; compute costs in the standalone producer. See
[the cost contract](docs/cost_manifest.md). Close the loader, reader and manifest
when retiring them; closing a reader does not stop the producer.

Use `anydataset.runtime.resolve_devices(...)` when an application must freeze
`"auto"` to the devices visible in the current process before handing work to
another process or a machine-specific router. The helper only resolves names;
it does not reserve devices or load a model.

## POSIX write permissions

AnyDataset-owned write workflows accept one shared permission value:

```python
from anydataset.store import DatasetWriter, WritePermissions

permissions = WritePermissions(file=0o640, directory=0o750)
DatasetWriter(
    "/data/my_anydataset",
    dataset_id="shared-store",
    permissions=permissions,
).write(samples)
```

An explicit value is the requested mode passed when the workflow creates a
file or directory. All workflow files, catalogs, and locks remain subject to
the process `umask`, default ACLs, and filesystem semantics. `permissions=None`
uses each operation's default requested mode under the same controls. Requested
file modes must include owner read and write (`0o600`); requested directory
modes must include owner read, write, and search (`0o700`). Materializer and
filter resumes require the same requested value that created their staging state but
do not track `umask`; keep the launcher `umask` stable when effective modes
must remain uniform. Dataset construction uses the separate
`cache_permissions=` keyword to opt into persistent AnyDataset-owned support
files such as source metadata, converted Parquet, and store-validation markers.
Canonical store reads otherwise keep validation state in process memory and
default `AudioView.FILE` to `FileBytes`. Filesystem extraction is an explicit
`file_mode="path"` operation and creates its cache and lease under
`ANYDATASET_HOME`.

Neither option chmods an existing path merely because a workflow selects it, or
controls `datasets` / `huggingface_hub` managed caches, files created by custom
sources or providers, process-private scratch, runtime logs, ACLs, ownership,
UID, or GID. See
[Public API Boundaries](docs/public_api.md#posix-write-permissions) for
the full ownership boundary.

## Feature documentation

Start with [Modules and usage](docs/modules.md) when choosing an import path;
the documents below explain each subsystem's full behavior.

The feature set is organized into three modules. Each module documents its
generate-while-read semantics where applicable.

| Module | Scope |
| --- | --- |
| [1. Dataset & cost-aware dataloader](docs/features/01_dataset_dataloader.md) | Core data model (`Spec`/`Source`/`Preset`/`Sample`/`Schema`/`View`/`Meta`), `DatasetUniverse` and `SelectionView`, source registration, cost-aware dynamic batching, DDP plan synchronization, schema collation. |
| [2. Materialization](docs/features/02_materialization.md) | Store format and writing, permission-bound view/sample/modality materialization, speaker conditioning, resumable fragment pipelines, and generate-while-read via two aligned read views: `open()` (fixed prefix) and `open_live()` (growing prefix, warn-and-wait). |
| [3. Filtering](docs/features/03_filtering.md) | Predicate contract, filter entrances (`apply` / `bind`+`produce` with `open()` / `open_live()`), decision cache identity and generations, quality rules, and generate-while-read aligned with materialization plus `RejectReplaceDataset`. |

Additional focused documents:

- [Filter cache details](docs/filter_cache.md) — decision cache generations,
  leases, and cleanup.
- [Online reject-replace](docs/online_filter.md) — `RejectReplaceDataset`.
- [Provider process service](docs/provider_service.md) — remote provider/filter
  execution.
- [Machine translation](docs/machine_translation.md) — sequential AnyDataset
  sources, concurrent cost-aware language branches, and stable flat reads.
- [Performance notes](docs/performance.md) — performance boundaries and
  benchmark entry points.
- [Logging](docs/logging.md) — source/materializer/filter run logs.
- [Three-slot virtual disk](docs/virtual_disk.md) — rotate bounded active and prefetch payload slots while keeping cost metadata fixed.
- [Quality notes](docs/speech_quality.md) and
  [translation quality](docs/translation_quality.md) — threshold semantics.
- [Python compatibility](docs/python_compatibility.md) — supported Python
  versions.

## Development

```bash
python -m compileall -q src tests examples
python -m ruff check src tests scripts examples
python -m ruff format --check src tests scripts examples
python -m basedpyright --pythonpath "$(python -c 'import sys; print(sys.executable)')"
python scripts/check_type_completeness.py
python -m pytest -q
```

## Release

See [Migrating to anydataset 3.0](docs/v3_migration.md) for the breaking
behavioral replacements (and [2.0](docs/v2_migration.md) for the earlier API
cleanup). Package major versions do not change the canonical store schema or
stable data identities.

```bash
python scripts/check_release.py
```

The package exposes `anydataset.__version__`, and the release check verifies
that it matches the `pyproject.toml` version before building. It runs pytest,
Ruff lint and format checks, BasedPyright, and the exported-type completeness
ratchet, then builds the sdist/wheel, runs `twine check`, and smoke-installs the
wheel in an isolated virtual environment. Use `--skip-build` when only the
version and test gate should run.
