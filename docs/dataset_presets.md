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
