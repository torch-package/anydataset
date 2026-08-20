# Waveform-to-file provider composition

`anydataset.provider.WaveformToFileProvider` composes an existing waveform
provider with a `WaveformFileEncoder`. It supports providers that return one
`AudioItem`, role-keyed audio batches, or complete canonical samples such as
`SourceReferenceTTSProvider`. Sample roles and non-audio items are unchanged.

Every encoded item contains canonical `AudioView.FILE` as `FileBytes`, keeps
the input metadata, and derives `AudioMeta.DURATION` from the source waveform
when it is absent. The wrapper forwards `batch_only`, delegates `call_batch()`,
and closes the wrapped provider, so it remains usable by materializer workers.

`OpusEncoder` is the built-in Ogg/Opus implementation. Its target sample rate,
bit rate, and VBR mode are explicit, validated, and pickleable. Model
or workspace bindings must include those values in their semantic provider
identity; cache paths, devices, and absolute model paths do not belong there.

PyAV and a libopus-enabled FFmpeg build are required only when
`OpusEncoder.__call__()` runs. Importing `anydataset.provider` does not load
PyAV or a model backend.

Model-consuming audio providers (including tokenizer and Whisper adapters)
explicitly reject `AudioView.FILE`. Decode canonical file bytes or paths in the
CPU/data-loading stage and pass `AudioView.WAVEFORM` to provider workers; this
keeps per-sample file I/O out of GPU inference. TTS reference providers follow
the same rule and accept waveform references only.
