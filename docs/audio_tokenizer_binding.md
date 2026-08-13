# Pinned audio-tokenizer bindings

`anydataset.provider.PinnedAudioTokenizerFactory` is the immutable boundary
between a published AnyTrain tokenizer registry entry and the canonical
AnyDataset audio view used by materialization.

`AudioTokenizerSpec` contains the input sample rate and structured
`AudioTokenizerStreamSpec` values. Every stream declares one vocabulary and
exactly one time-axis contract: `frame_rate` or `fixed_units`. Constructing a
descriptor, pickling it, and reading `provider_id` do not import AnyTrain or
load a model. Calling the factory first compares the pinned backend identity
and complete structured spec with the current AnyTrain registry, then loads the
tokenizer and wraps it in `AudioTokenizerProvider`.

Published `audio-tokenizer-v1:*` identities retain their historical flattened
hash payload for compatibility. Structured `fixed_units` participates in
runtime drift validation but does not silently alter those hashes. A future
identity that hashes the full structured contract requires a new explicit
identity version and store migration.

Dataset source identity, filters, device placement, cache paths, batching, and
writer concurrency are outside this descriptor. A workspace or application
pins the approved preset/artifact/revision/spec and combines the factory with
`anydataset.store.MaterializedViewBinding`. Producer descriptors use
`access=MaterializedViewAccess.WRITE` with this factory; independent training
and evaluation descriptors use `MaterializedViewAccess.READ` and omit the
provider factory.
