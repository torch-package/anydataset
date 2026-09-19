# Dataset presets

Built-in presets own both a physical source specification and the mapping from
raw rows to canonical samples. Construct the typed class when dataset-specific
parameters matter, use `AnyDataset.preset(...)` for enum-driven construction,
or use `Preset.X.spec(...)` when only the physical source identity is needed.

## CoVoST 2

`CoVoST2` exposes only released translation directions and normalizes upstream
configuration aliases such as `zh` to `zh-CN` and `sv` to `sv-SE`. It maps the
selected mirror row to source waveform, source transcript, and target
translation items. A released language that cannot be represented by `Lang`
fails explicitly rather than losing language metadata.

The typed `repository` parameter may select a compatible distribution mirror;
it does not expose arbitrary Hugging Face loader options. Stable application
resources should fix both repository and revision instead of passing them
through from end users.

```python
from anydataset.presets import CoVoST2

validation = CoVoST2(
    source_lang="zh-CN",
    target_lang="en",
    revision="<pinned mirror revision>",
)
```

## LibriTTS

`LibriTTS` accepts official hyphenated split names and maps them to the split
and configuration names used by the current distribution mirror. Its stable
sample contains the decoded waveform, speaker id, normalized English text, and
no mirror-specific row identifiers. Its typed `repository` parameter follows
the same compatible-mirror boundary as CoVoST 2.

```python
from anydataset.presets import LibriTTS

validation = LibriTTS(split="dev-clean", revision="<pinned mirror revision>")
```

Both presets are map-style and lazy: source preparation occurs on the first
length, index, or iteration access. Every decoded waveform mapping derives a
finite positive `AudioMeta.DURATION` from its time dimension and sample rate.

## Seed-TTS

`SeedTTS` maps the `yuekai/seed_tts` zero-shot evaluation rows to source prompt
audio/text and target text. The `test_zh`, `test_en`, and `test_hard` splits
carry their corresponding language metadata; `target_audio` is retained when
the distribution provides a ground-truth waveform.

```python
from anydataset.presets import SeedTTS

test = SeedTTS(split="test_en")
```

The default split is `wenetspeech4tts`; the evaluation splits are also
available as `test_zh`, `test_en`, and `test_hard`.

## CVSS-T

`CVSST` exposes the target side published by the `google/cvss` Hugging Face
loader: synthesized English target waveform and normalized target text. The
source Common Voice recording is not present in a CVSS-T row and is therefore
not fabricated as a canonical item; applications that need both sides should
join it separately by the upstream file id. `source_lang` selects one source
language, while `languages` can select an ordered set of source languages for
the physical loader.

```python
from anydataset.presets import CVSST

target = CVSST(split="train", source_lang="zh")
```

## Emilia

`Emilia` maps the `amphion/Emilia-Dataset` speech rows to one canonical
default-role audio/text sample. The decoded `mp3` field becomes
`AudioView.WAVEFORM`; nested `json` metadata supplies the transcript,
canonical language, speaker id, and source duration. The dataset publishes
English, Chinese, German, French, Japanese, and Korean rows. Its default
physical split is `train`; language and edition selection are physical shard
options rather than canonical sample fields. `Emilia(...)` remains map-style;
`Emilia(...).streaming()` explicitly returns an `IterableAnyDataset` backed by
Hugging Face streaming for datasets that cannot be materialized locally.

```python
from anydataset.presets import Emilia

train = Emilia(split="train")

# Restrict the physical download to German shards from the original edition.
german = Emilia(language="de", subset="emilia")

# Preserve the same source selection and parser while reading shards lazily.
german_stream = german.streaming()
```

## YODAS

Validated classic16-bit PCM WAV members on little-endian hosts decode directly
to float32 with exact power-of-two scaling and unchanged channel/frame order.
All other widths/formats/hosts still require TorchCodec; decode errors are not
caught as a fallback. RIFF validation and structured EmptyAudio evidence remain
unchanged, including duplicate/truncated/partial-frame rejection. This does not
resample, crop, filter or change source/row identity. Byte parity against native
TorchCodec is tested across all signed16values and multichannel/extra-chunk WAVs.
The scoped diagnostic's `--compare-native` additionally checks each real raw
row, alternating invocation order; raw reading and parity hashing are excluded
from its decoder timers. Full preset timing includes labels/SHA whereas native
timing covers decoder construction and samples only; do not equate these with
whole-producer supply throughput.

`YODAS` maps the public `espnet/yodas` WebDataset audio shards to canonical
audio-only samples. The repository contains about 369,510 hours across 149
languages and is split into bounded `<language><shard>` archives. The preset
uses the generic `webdataset` builder, so it does not depend on the deprecated
dataset loading script and remains compatible with pinned `hf://` shard URLs.
It does not fabricate transcript fields: YODAS text sidecars should be joined
by an explicit inventory when a CTC stage needs them.

```python
from anydataset.presets import YODAS

# All languages and both manual/automatic caption tiers.
acoustic = YODAS(revision="<pinned revision>")

# Select a language or explicit deterministic shard list.
english = YODAS(language="en", caption="all")
canary = YODAS(subset=("en000", "de000"), revision="<pinned revision>")

# Metadata-only discovery: resolves the requested ref to an exact commit and
# pairs every audio archive with its duration and optional text sidecar.
catalog = YODAS.catalog(
    revision="main",
    expected_revision="<previously frozen 40-character commit SHA>",
)
ctc_archives = tuple(item for item in catalog.archives if item.text_path is not None)
```

`caption="manual"` selects shard names whose first tier digit is `0` and
`caption="automatic"` selects tier digit `1`. `subset="all"` (the default)
selects every shard; no full waveform or token mirror is materialized by the
preset, making it suitable for a VirtualDisk active/prefetch ring.

`YODAS.catalog(...)` calls the lightweight Hub repository-info endpoint and
does not download audio archives or sidecars. It returns immutable
`YODASCatalog` / `YODASArchive` values sorted by stable `archive_id`. The
catalog records both the requested ref and its resolved exact commit SHA,
requires audio and duration paths to be one-to-one, and represents the 22
currently missing text sidecars as `text_path=None`; acoustic and CTC callers
therefore retain separate, explicit coverage. Duplicate files, malformed
archive paths, orphan duration/text sidecars, an empty selection, missing
license/revision metadata, and an `expected_revision` mismatch all fail
closed. `HF_ENDPOINT` is honored for Hub mirrors.

Repository enumeration is intentionally not a training-startup hot path. A
production inventory should serialize the resolved catalog to an atomic,
content-addressed snapshot and resume duration-sidecar downloads from that
snapshot instead of resolving a mutable Hub ref for every run.

## UniST

`UniST` is a codec-token dataset rather than a waveform dataset. Its samples
contain source and target text plus `AudioView.GLM4` and
`AudioView.BICODEC` views. The latter uses the shared `bicodec_global` stream
with the role-specific semantic stream; no waveform view is inferred.

```python
from anydataset.presets import UniST

train = UniST(split="train")
validation = UniST(split="validation")
test = UniST(split="test")
```

The official distribution exposes exactly `train`, `validation`, and `test`.
