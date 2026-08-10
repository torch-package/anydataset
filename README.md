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
and parser. Built-in presets are all map-style: `MNIST`, `CIFAR10`, `FSD50K`,
`COMMON_VOICE`, `FLEURS`, `LIBRISPEECH_ASR`, `ESC50`, `NSYNTH`, and `WMT19`.
Built-in presets are not exposed on `IterableAnyDataset`; use it only for custom
sources that are truly stream-only. Both constructors accept `transforms=...`
for item-level transforms after parsing.

```python
from anydataset import AnyDataset
from anydataset.types import AudioView, Modality, Role

dataset = AnyDataset.preset("fleurs", split="validation")
sample = dataset[0]

audio = sample[Role.DEFAULT, Modality.AUDIO]
waveform, sample_rate = audio.views[AudioView.WAVEFORM]
```

A quick dataflow example: define a schema, plan cost-aware dynamic batches, and
collate:

```python
from anydataset import AnyDataset, Spec, Source
from anydataset.dataset import collate_fn
from anydataset.types import AudioReq, AudioView, Modality, Role

dataset = AnyDataset.preset("fleurs", split="train")
dataloader = dataset.dataloader(
    costs=lambda row: row["frames"],
    max_batch_memory=64_000,
    shuffle=True,
    collate_fn=collate_fn(
        {
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.WAVEFORM}),
            )
        }
    ),
    num_workers=4,
)
batch = next(iter(dataloader))
```

## Feature documentation

The feature set is organized into three modules. Each module documents its
generate-while-read semantics where applicable.

| Module | Scope |
| --- | --- |
| [1. Dataset & cost-aware dataloader](docs/features/01_dataset_dataloader.md) | Core data model (`Spec`/`Source`/`Preset`/`Sample`/`Schema`/`View`/`Meta`), `DatasetUniverse` and `SelectionView`, source registration, cost-aware dynamic batching, DDP plan synchronization, schema collation. |
| [2. Materialization](docs/features/02_materialization.md) | Store format and writing, view-transform materialization (`ViewMaterializer`, `SampleMaterializer`), modality-addition materialization (`ModalityMaterializer`, speaker conditioning), resumable fragment pipelines, and generate-while-read via two aligned read views: `open()` (fixed prefix) and `open_live()` (growing prefix, warn-and-wait). |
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
- [Quality notes](docs/speech_quality.md) and
  [translation quality](docs/translation_quality.md) — threshold semantics.
- [Python compatibility](docs/python_compatibility.md) — supported Python
  versions.

## Development

```bash
python -m compileall -q src tests examples
python -m ruff check src tests scripts examples
python -m basedpyright --pythonpath "$(python -c 'import sys; print(sys.executable)')"
python scripts/check_type_completeness.py
python -m pytest -q
```

## Release

```bash
python scripts/check_release.py
```

The package exposes `anydataset.__version__`, and the release check verifies
that it matches the `pyproject.toml` version before building. It runs pytest,
Ruff, BasedPyright, and the exported-type completeness ratchet, then builds the
sdist/wheel, runs `twine check`, and smoke-installs the wheel in an isolated
virtual environment. Use `--skip-build` when only the version and test gate
should run.
