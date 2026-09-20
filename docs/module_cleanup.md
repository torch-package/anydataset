# Module Cleanup Discussion

> Historical record: cost producer/manifest/reader APIs described below have
> been removed. See [dataset metadata and cost functions](dataset_metadata_cost.md)
> for the current contract and migration.

Status: implemented for 2.0. This document retains the accepted rationale,
proposal-time alternatives, and migration gates that guided the work. The
section status paragraphs record the implementation outcome; this discussion is
not itself the public API contract.

## Working method

Review one stable abstraction at a time. For each module:

1. State what the module owns and explicitly does not own.
2. Separate naming or layout concerns from behavioral problems.
3. Prefer dependency and contract improvements over mechanical file splitting.
4. Preserve behavior and stable public imports unless a breaking change is
   explicitly accepted.
5. Agree on the target boundary and verification gate before editing code.

The proposed review order is:

1. `types` and the top-level public surface.
2. `dataset`, selection, and morphology.
3. sources, presets, and dataset resolution.
4. filtering.
5. store and materialization.
6. providers and the provider service.
7. quality rules.
8. machine translation orchestration.
9. private runtime and I/O infrastructure.

## 1. Types and public surface

### Status

Implemented for 2.0. Canonical types remain passive, preset registry validation
belongs to the preset layer, and named audio-tokenizer bindings belong to the
provider boundary.

Working agreement so far:

- the generic capability is named audio tokenizer, not codec;
- canonical `AudioView` values remain in `types`;
- tokenizer-name bindings belong to the provider boundary;
- explicit startup-time registration is allowed under the runtime constraints
  below;
- registration does not store loaded models and workers receive already
  resolved output contracts rather than consulting parent-process state.
- `Preset.spec()` remains public and lazy, while registry completeness moves
  from import-time validation to typed registry keys and release tests.
- `types.item` remains an intentional public namespace for type-dense internal
  modules, while application documentation prefers flat type imports.
- runtime tokenizer registration binds names only to existing canonical
  `AudioView` contracts; extending the canonical view vocabulary remains an
  explicit versioned code and schema change.

### Intended boundary

`anydataset.types` owns passive canonical data contracts:

- `Sample`, `Schema`, `Reference`, and their item and requirement unions;
- role, modality, view, and metadata enums;
- immutable item payload containers and their local invariants;
- physical `Spec`, source keys, preset names, and language labels;
- pure conversions whose meaning belongs to those contracts.

It should not own provider selection policy, provider preset-name mappings,
store or filter behavior, or import-time validation of a higher-level registry.
Importing `anydataset.types` should not load concrete presets or providers.

### Current strengths

- The canonical sample shape is explicit:
  `Mapping[tuple[Role, Modality], Item]`.
- Item and requirement variants enforce enum-keyed mappings and immutability.
- `Spec` remains limited to physical source identity and load options.
- The package has an explicit `__all__` and public API regression tests.
- `Preset.spec()` provides a concise and widely used physical-spec entrance.

These properties should be preserved. File length alone is not a reason to
split `types/item.py`; its item, requirement, enum, and canonical alias
definitions are strongly coupled.

### Structural concerns

#### Audio tokenizer preset names in the type layer

The proposed lookup maps an integration-level audio tokenizer preset name to
the canonical `AudioView` that stores its output. The essential abstraction is
the tokenizer capability, not whether its implementation happens to contain an
audio codec. The API should therefore use tokenizer terminology, for example
`audio_view_for_tokenizer(preset)`, rather than `audio_view_for_codec(preset)`.

`AudioView` belongs in the type layer, but knowledge of registered tokenizer
preset names is provider integration policy. Keeping that mapping in
`types/item.py` would make the otherwise passive type layer a source of truth
for provider registration names. It would also create two places that must
evolve together when a tokenizer preset is added or renamed.

Proposed direction:

- keep `AudioView` and structured audio-token payload contracts in
  `anydataset.types`;
- place tokenizer preset-name to `AudioView` mapping next to
  `AudioTokenizerProvider`;
- expose `audio_view_for_tokenizer(...)` lazily from `anydataset.provider` if
  it is intended as a public integration API;
- do not add a codec-named compatibility alias while the proposed helper is
  still uncommitted and has no production callers;
- retain model proper names such as `BiCodecProvider` and persisted canonical
  view values such as `AudioView.BICODEC`; this terminology change targets the
  generic capability, not model identities or stored data.

Recommendation: treat the mapping as audio-tokenizer integration policy and
move it to `anydataset.provider`.

##### Alternative: a registry defined by `types`

Another possible design is to define a tokenizer-to-view registry in `types`
and let provider modules register tokenizer names against canonical `AudioView`
members. This separates the registry mechanism from individual provider
implementations, but it introduces an initialization problem:

- provider modules are loaded lazily, so a lookup performed before those
  modules are imported would see an incomplete registry;
- making `types` import providers to force registration would recreate the
  dependency inversion this cleanup is intended to remove;
- relying on application import order would make the same lookup succeed or
  fail depending on unrelated imports;
- a mutable process-global registry would also need duplicate-registration,
  conflict, thread-safety, and worker-spawn semantics.

A `types`-owned registry is therefore suitable only if registrations describe
canonical storage identifiers independently of provider availability and are
installed deterministically when `types` is imported. Provider import side
effects should not determine whether canonical data can be interpreted.

If the actual requirement is third-party tokenizer-provider extensibility, the
registry belongs at the provider extension boundary instead. A provider
registry can bind an integration name to an existing `AudioView`, load built-in
bindings deterministically, and expose explicit `register_audio_tokenizer(...)`
and lookup APIs without making `types` mutable or import-order dependent.

The registry should not be placed in `provider/types.py`. A registry owns
state, conflict rules, registration, and lookup behavior; naming that module
`types` would hide its runtime responsibilities. The local naming rule is:

- rename the generic implementation module from `provider/codec.py` to
  `provider/audio_tokenizer.py`, matching its `AudioTokenizerProvider` contract;
- keep the mapping and lookup in `provider/audio_tokenizer.py` while they are
  part of that integration and remain small;
- introduce `provider/registry.py` only if registration becomes a distinct
  public extension contract with multiple consumers or provider categories;
- keep a registration record or protocol beside the registry that enforces it,
  rather than creating a generic type-collection module;
- never require importing every concrete provider module for built-in lookup
  completeness. Built-in bindings must be available deterministically, while
  third-party bindings use an explicit registration entrance.

##### Runtime registration constraints

Runtime registration is acceptable when it is an explicit startup operation,
not an incidental provider-import side effect. The existing source registry is
a useful precedent: it rejects duplicate keys and requires identity policy to
be registered before the corresponding `Spec` is resolved.

An audio-tokenizer registry should follow equivalent constraints:

- registration happens before the first lookup for that name;
- duplicate names are rejected instead of silently replacing a binding;
- the registry stores immutable metadata or a reproducible factory, never a
  loaded model, CUDA object, or device-bound tokenizer instance;
- a resolved binding contains the explicit `AudioView` output passed to the
  provider/materializer, so workers do not need to consult parent-process
  registry state;
- if a worker must perform lookup by name, registration must be reproducible in
  every spawned process through an importable bootstrap or deterministic plugin
  discovery mechanism;
- the tokenizer name is not sufficient materialization provenance by itself;
  `provider_id` must still identify the semantic model recipe and adapter;
- registration is startup configuration. Mutation after workers or
  materialization have started is unsupported.

Under these rules, runtime registration does not conflict with `spawn`: the
parent resolves the binding before process creation and sends a concrete,
picklable provider factory and output contract to workers. It becomes unsafe
when workers rely on a mutable registry that was populated only in the parent,
or when a registration can change the meaning of a previously resolved name.

##### Registry scope versus canonical view extensibility

A runtime tokenizer registry can bind a name only to an existing `AudioView`.
It cannot safely create new enum members, payload contracts, collate behavior,
or store path meanings at runtime. The distinction is:

- tokenizer registration is an integration lookup from a runtime preset name
  to an already versioned canonical output contract;
- adding a canonical audio view changes the closed sample/schema vocabulary and
  may affect collation, manifests, payload validation, and persisted stores.

For the current 1.x contract, the registry should remain a binding mechanism,
not a canonical type-extension mechanism. A new tokenizer may register against
an existing `AudioView` only when it produces exactly that view's semantic and
payload contract. A genuinely new representation requires an explicit
`AudioView` addition, payload contract, tests, and any necessary schema or
migration decision in a normal release.

An alternative would replace model-specific enum members with runtime-qualified
tokenizer view keys. That would allow arbitrary tokenizers and multiple named
token streams, but it would require redesigning `View`, `Schema`, store path
serialization, manifest parsing, collation dispatch, and compatibility rules.
It is a format/API project rather than a cleanup of `types`, and is not proposed
without a concrete coexistence or third-party-view requirement.

#### Preset registry validation during import

`types/preset.py` currently imports `presets.registry` and validates registry
coverage while `anydataset.types` is imported. This reverses the intended
dependency direction: the preset layer should depend on canonical types, not
the other way around. It also gives a passive type import a cross-module side
effect.

Proposed direction:

- retain `Preset.spec()` as the deliberate lazy dispatch from a preset name to
  its physical `Spec`;
- remove automatic registry coverage validation from module import;
- make the preset registry use `Preset` keys instead of a second set of raw
  string keys;
- enforce complete one-to-one coverage in a focused registry test.

This keeps the ergonomic public method while moving consistency enforcement to
the layer that owns the duplicated registration table.

Alternatives not recommended:

- storing concrete module and class names on `Preset` enum members would make
  the canonical type layer own preset implementation layout;
- generating a runtime enum from the registry would weaken static typing,
  pickle stability, and ordinary enum imports;
- retaining import-time validation would catch a release-time programming
  error on every application import. The release test suite is the appropriate
  enforcement point because registry completeness cannot vary in production.

The intended dependency direction is `presets.registry -> types.Preset`.
Calling `Preset.spec()` remains an explicit lazy boundary crossing, while merely
importing `anydataset.types` does not load or validate the preset registry.

#### Duplicate package and module entrances

`anydataset.types` exports both the canonical names and the `item` module
object. This initially appears to be a duplicate entrance, but the module
namespace has a concrete purpose: type-dense implementations such as collation,
store reading, and manifest indexing use `item.X` to keep related canonical
types qualified without repeating a large import list. This layout was also
part of the prior import-cycle and BasedPyright completeness cleanup.

Removing `item` from `__all__` would not make the import path unavailable:
Python still permits importing the `anydataset.types.item` submodule. It would
mainly make the compatibility promise less explicit while forcing internal
code toward noisier imports or a private alias.

Recommendation:

- retain `item` as an intentional public namespace as well as the flat
  package-level type exports;
- prefer flat `from anydataset.types import ...` imports in application-facing
  documentation;
- allow `from anydataset.types import item` in type-dense internal modules
  where qualification improves readability;
- do not add another alias, forwarding module, or major-version removal plan
  without a broader redesign of the canonical type surface.

### Proposed target

After the cleanup:

- `types/item.py` remains the canonical item, requirement, enum, and alias
  definition module;
- `types/preset.py` defines `Preset` and its explicit lazy `spec()` dispatch,
  without registry validation at import time;
- `presets/registry.py` owns concrete preset registrations;
- `provider/audio_tokenizer.py` owns the generic audio-tokenizer adapter and
  its preset-name mapping to `AudioView`;
- `types/__init__.py` remains the preferred stable import surface for canonical
  types.

### Compatibility and migration

- No persisted sample, store, manifest, or pickle schema should change.
- `Preset.spec()` and all existing committed stable imports should remain.
- Renaming the uncommitted lookup to tokenizer terminology does not require a
  compatibility shim.
- No audio, image, or text type should be renamed as part of this cleanup.
- No modality-specific file split is proposed in this pass.

### Verification gate

If this proposal is accepted and implemented, verify it with:

- focused audio-tokenizer mapping and preset registry tests;
- public API boundary tests;
- preset lazy-import tests;
- Ruff and BasedPyright;
- the exported-type completeness ratchet;
- the existing canonical dataset and resolver tests.

### Discussion questions

1. Is an audio tokenizer preset an integration policy owned by `provider`, or
   a permanent canonical identifier owned by `types`?
2. Should the `item` module object remain an indefinitely supported import, or
   be recorded as a possible major-version removal?
3. Is test-time preset registry validation sufficient, or should the registry
   expose an explicit validation function for release tooling as well?

## 2. Dataset core and morphology

### Status

Implemented for 2.0. Dataset selection, loading, schema collation, and the
speaker-first morphology contracts follow the boundary below. The flat-input
construction of `SpeechGridView` remains provisional as noted in its design.

Working agreement so far:

- lower-level grouped speaker audio, block, grid, and selection classes are not
  required as supported public APIs;
- speech-grid consumption should have one speaker-first morphology contract;
- speaker assignment and cartesian expansion remain producer-side dataset
  transforms.

### Intended boundary

`anydataset.dataset` owns the logical dataset and loader contracts above raw
sources and below store, filter, and provider workflows:

- iterable and map-style dataset bases;
- append-only growth and stable universe/sample identity;
- static and live selection views at the read boundary;
- cost-aware loading and collation;
- reusable audio, speech, and speech-grid morphology contracts.

It should not own concrete source preparation, preset field mapping, store
publication, filter decisions, model providers, or training-framework assembly.

### Current strengths

- `AnyDataset` and `IterableAnyDataset` have distinct map and stream semantics.
- `DatasetUniverse` separates complete operation coverage from returned
  selection.
- `sample_id` is the one-to-one lineage key; dense indexes remain local.
- `SpeechGridBatch` explicitly preserves `[batch, speaker, text, channel, time]`
  and per-sample axis labels.
- cost-aware batching has an explicit immutable configuration object and DDP
  ownership rules.

These contracts should remain stable while implementation responsibilities are
made easier to locate.

### Speaker production versus speech-grid consumption

`dataset/speaker.py` currently contains two different layers:

- producer-side canonical dataset transforms: `SpeakerAssignment`,
  `SpeakerIdDataset`, and `SpeakerCartesianDataset`;
- consumer-side grid assembly and tensor loading: `SpeakerAudioRow`,
  `GroupedSpeakerAudioDataset`, `SpeakerAudioBlock`, `SpeakerAudioGrid`,
  `SpeakerAudioSelection`, and audio-view-specific padding helpers.

The second layer is used only by `dataset.morphology.grid` and its focused test
module. It also has an axis mismatch: `SpeakerAudioBlock` stores tensors as
`[text, speaker, ...]`, while the public `SpeechGridBatch` contract is
`[speaker, text, ...]`. `speech_grid_batch(...)` bridges the two by transposing
the intermediate block.

This creates three representations for one concept:

1. text-major flat cells in physical/materialized order;
2. text-first `SpeakerAudioBlock` tensors;
3. speaker-first `SpeechGridBatch` tensors.

The flat order is a valid storage detail, but the second public-looking shape
does not add an independent contract.

#### Minimal option

Move the grid classes and tensor helpers from `dataset/speaker.py` into
`dataset/morphology/grid.py`, retaining all current classes and the transpose.
This improves file ownership but preserves duplicate grid representations.

#### Recommended option

Use one public speech-grid morphology:

- keep only speaker assignment and cartesian expansion in
  `dataset/speaker.py`;
- let `dataset/morphology/grid.py` own flat-cell indexing, rectangular
  selection, waveform loading, padding, and axis validation;
- treat text-major flat ordering as private physical indexing;
- assemble speaker-first tensors directly into `SpeechGridBatch`;
- keep `SpeechGridView` and `speech_grid_collate` as the public consumption
  contracts;
- absorb `SpeakerAudioGrid` into `SpeechGridView` or private morphology helpers;
- remove `GroupedSpeakerAudioDataset`, `SpeakerAudioBlock`,
  `SpeakerAudioGrid`, and `SpeakerAudioSelection` as intermediate contracts;
- make `speech_grid_batch(...)` private or eliminate it, because its current
  public signature accepts the otherwise non-public `SpeakerAudioBlock` type.

`AudioView.SPEAKERS` and `AudioView.SPEAKER_LENGTHS` are stable canonical enum
members and may exist in persisted stores, so this cleanup should not silently
remove or reinterpret them. The new morphology path should not require them;
any later removal needs an explicit API/schema decision rather than a hidden
compatibility path.

#### Proposed `SpeechGridView` construction

Without the lower-level grid API, `SpeechGridView` must be directly usable. Its
public construction boundary should accept:

- one text-major flat map-style cell dataset;
- the ordered speaker IDs;
- the ordered text labels;
- one explicit audio reference used only to extract waveform from each canonical
  cell.

The grid axes are exactly `speaker_ids x texts`. `Role`, `source_index`, and a
parallel `SpeakerAudioRow` descriptor are not grid concepts. A role may exist
upstream while producing canonical cells, and `audio_ref` may contain a role as
an extraction adapter, but neither becomes an axis or axis label.

For example:

```python
SpeechGridView(
    cells=text_major_flat_dataset,
    speaker_ids=("speaker-a", "speaker-b"),
    texts=("text-0", "text-1", "text-2"),
    audio_ref=(Role.DEFAULT, Modality.AUDIO),
)
```

The text axis is arbitrary in length: three, four, or more texts use the same
contract. A text-major flat dataset ordered as:

```text
(text-0, speaker-a), (text-0, speaker-b),
(text-1, speaker-a), (text-1, speaker-b)
```

produces a view with shape `(speaker=2, text=2)` and a batch with shape
`[1, 2, 2, channel, time]`.

The constructor requires
`len(cells) == len(texts) * len(speaker_ids)`. Every consecutive speaker-sized
cell group is one physical text row. The explicit `texts` and `speaker_ids`
arguments are authoritative axis labels. If cells also carry corresponding
metadata, the view may validate it, but it must not require roles or infer grid
axes from role names. Each selected audio item must provide a waveform. The view
assembles the requested rectangle directly as
`[batch=1, speaker, text, channel, time]`.

`SpeechGridView.full()`, `by_speaker()`, `by_text()`, and `cell()` remain the
public read operations and return `SpeechGridBatch` directly. The view is
waveform-only because the public speech-grid morphology contract is waveform +
text. Tokenizer-specific padding and structured token payload handling do not
belong in this module.

The current `SpeakerAudioRow(source_index, role)` parallel row descriptor is not
carried into the public morphology. `by_text()` indexes the explicit `texts`
axis. Text-axis position and the actual text labels are the public
correspondence, matching `SpeechGridBatch`.

This construction is provisional. The axes remain explicitly
`speaker_ids x texts` and have no role dimension. Requiring callers to provide
a text-major flat dataset may expose too much physical layout, so the eventual
constructor may instead accept a producer with direct `(speaker, text)` access.
That input question is deferred until implementation design.

### Dataset, selection, and view

The agreed public model is:

```text
complete dataset + selection(s) -> dataset view
```

The three responsibilities should remain distinct:

- `DatasetUniverse` owns the complete map-style sample space and stable lineage
  identity used across operations;
- `Selection` owns membership decisions for exactly one universe and never
  exposes sample payloads, costs, or shuffle behavior;
- `SelectionView` is the map-style dataset returned to consumers. It applies
  one or more selections as an ordered intersection and delegates payload,
  identity, cost, and shuffle access to its universe.

Static and live selection implementations may differ in waiting and sealing,
but both implement the same `Selection` contract. Live reader and projection
machinery can remain private; liveness is behavior of a selection/view, not a
second public dataset model. `DecisionSet` and `StaticSelection` are concrete
ways to construct fixed membership and do not change the three-part model.

#### `IndexSelection` responsibility conflict

Implemented for 2.0: `IndexSelection` becomes a real `Selection`
bound to a `DatasetUniverse`. The existing dataset-wrapper behavior may be
removed without a compatibility alias.

The current `IndexSelection` is a `MapStyleABC` wrapper that directly returns
samples. Despite its name, it is therefore a second dataset-view abstraction,
not an implementation of the public `Selection` protocol. It also bypasses
`DatasetUniverse` and its `sample_id` lineage rules. There are no source callers
in this repository outside its own tests, but it is currently exported as a
public API.

The target is to make `IndexSelection` a real selection:

```python
universe = DatasetUniverse(dataset)
selection = IndexSelection(universe, indices=(1, 3, 4))
view = SelectionView(universe, (selection,))
```

It will implement membership, selected-index lookup, length, and lineage-aware
`rebase()`, but not `MapStyleABC` or sample access. `SelectionView` remains the
only selected dataset. This is an explicitly accepted breaking correction to
the current `IndexSelection(dataset, indices)` behavior.

Alternatives are less coherent:

- renaming the existing wrapper to `IndexView` preserves a second view class;
- keeping it unchanged preserves two meanings of “selection”;
- hiding index selection behind a `SelectionView.from_indices(...)` convenience
  avoids a concrete selection type but makes the underlying selection harder to
  compose or rebase directly.

#### View construction

Implemented for 2.0: `DatasetUniverse.select(selection)` is the
primary public entrance for the first selection, and
`SelectionView.select(selection)` composes later intersections.

The current public construction repeats internal representation details:

```python
SelectionView(universe, (selection,))
```

The tuple exists because a view intersects multiple selections, but callers
should not need to construct that tuple for the common case. The public algebra
is expressed directly on the complete dataset:

```python
view = universe.select(selection)
view = view.select(another_selection)
```

`DatasetUniverse.select()` creates the first `SelectionView`;
`SelectionView.select()` already creates the next intersection. Both methods
would reject a selection bound to a different universe. An unselected universe
remains a dataset itself, so no empty `SelectionView` is needed in ordinary
public code.

`SelectionView` remains a public result type. Its direct multi-selection
constructor may remain available for integration code, but documentation and
application call sites should use `universe.select(...)` and chained
`view.select(...)` so the tuple is not the primary API.

### Loading, batching, and collation

These are three separate responsibilities:

- schema or morphology collation converts a sequence of samples into a typed
  batch and owns padding/mask semantics;
- cost-aware batching plans sample indexes under memory, padding, locality, and
  distributed constraints without loading payloads;
- loading binds a dataset, batching policy, sample order, costs, and PyTorch
  worker/runtime options into a concrete `DataLoader`.

`CostBatching` is therefore a valid dataset-independent policy object. It is
shared by ordinary loading, materialization workers, and translation
orchestration. `LoadingPlan` is the dataset-bound assembly object. The private
`_BatchSampler` and `_DataLoader` are execution machinery rather than additional
public concepts.

#### Duplicate loader entrances

Implemented for 2.0: `dataset.loading(...).build()` becomes the only
public DataLoader entrance. `MapStyleABC.dataloader(...)` is removed from the
public dataset contract without a compatibility alias.

The current `MapStyleABC` exposes both:

```python
dataset.dataloader(costs=..., max_batch_memory=..., ...)
```

and:

```python
dataset.loading(preset=...).costs(...).batching(...).runtime(...).build()
```

`LoadingPlan.build()` ultimately forwards nearly the same parameter set back to
`MapStyleABC.dataloader()`. This creates two public configuration surfaces,
duplicates validation/default ownership, and lets callers bypass the auditable
plan and named presets.

The target boundary is:

- `dataset.loading(...)` is the one public loader-configuration entrance;
- `LoadingPlan` owns validation, presets, effective configuration, and
  `build()`;
- concrete DataLoader construction moves to private batching/runtime machinery;
- `MapStyleABC` retains only the dataset hooks required by planning:
  `cost_row()`, `refresh()`, planning length, and dataset-owned ordering.

This removes the giant public `MapStyleABC.dataloader(...)` signature rather
than moving it elsewhere unchanged. `LoadingPlan.build()` may call the private
`_DataLoader` directly or a narrow private executor.

#### Duplicated batching policy fields

Implemented for 2.0: `LoadingPlan` owns one nested `CostBatching`
value and no longer duplicates its five policy fields.

The pre-2.0 implementation stored `cost_aggregation`, `planning_window`,
`max_padding_ratio`, and `ordered` as its own fields, then reconstructed a
`CostBatching` from those values. `LoadingPlan.batching(...)` also created a
temporary `CostBatching` only to validate the same values before copying them
back into the plan.

Those fields have one semantic owner: `CostBatching`. The loading plan will
contain that value instead of denormalizing it:

```python
@dataclass(frozen=True)
class LoadingPlan:
    dataset: _LoadableDataset
    preset: LoadingPreset
    cost_batching: CostBatching = field(default_factory=CostBatching)
    # dataset-bound budget, ordering, distributed, and runtime fields follow
```

`LoadingPlan.batching(...)` remains the ergonomic immutable builder, but updates
the nested `CostBatching` value. Named loading presets construct their chosen
policy explicitly. `effective_config()` can report the policy under one
`cost_batching` mapping instead of pretending the policy fields are independent
loader settings.

The memory budget, maximum sample count, locality window, distributed plan
window, shuffle/sampler, and worker kwargs remain on `LoadingPlan`: they bind
the policy to a concrete dataset/runtime and are not part of the reusable
packing policy.

#### Domain-specific loading preset name

Implemented for 2.0: rename the generic preset from `remote_audio`
to `locality_aware` without a compatibility alias.

The `remote_audio` preset does not configure remote access, audio loading,
audio collation, or worker behavior. Its actual policy is generic:

- require explicit costs;
- use larger planning and locality windows;
- keep callable metadata costs bounded by the planning window;
- keep the ordinary padding-ratio bound.

The same access pattern applies to images, video, large arrays, and any
shard-backed payload where global cost sorting would create expensive random
reads. Encoding `audio` in the preset name makes a generic loader policy look
like a morphology contract and leaves non-audio callers without the natural
entrance.

The recommended preset vocabulary is:

- `sequential`: unit-cost source order by default;
- `cost_aware`: generic cost-aware packing;
- `locality_aware`: cost-aware packing constrained to source-local windows,
  with bounded lazy cost planning by default.

This renames `remote_audio` to `locality_aware` without a compatibility alias.
The preset keeps its generic planner boundary; its callable-cost and DDP
planning defaults are bounded and do not move audio loading into the generic
planner.

#### Generic schema batch versus morphology batches

Implemented for 2.0: rename the generic schema-driven `Batch` to
`SchemaBatch` without changing the three morphology batch names.

The two collate families have different stable outputs and should not be merged
or selected implicitly:

- `collate_fn(schema)` preserves the canonical reference/item mapping for any
  schema and returns all requested views, metadata, and padding masks;
- `audio_collate`, `speech_collate`, and `speech_grid_collate` deliberately
  project samples into fixed task-facing morphology contracts.

The generic result is currently named only `Batch`, while it is exported next
to `AudioBatch`, `SpeechBatch`, and `SpeechGridBatch`. At that public surface,
`Batch` does not state what distinguishes it from the other three. Its defining
property is that its structure is selected by a canonical `Schema`.

The agreed rename is:

```text
Batch -> SchemaBatch
```

`collate_fn(schema)` can keep its conventional PyTorch factory name and return
`SchemaBatch`. The `sample` field can also remain: it intentionally preserves
the canonical `Sample` mapping shape while each requested field contains
batched values. Renaming it to `data` would restore the ambiguous wrapper
vocabulary already rejected by the canonical sample contract.

No automatic conversion is introduced between `SchemaBatch` and morphology
batches. Provider batch APIs consume `SchemaBatch`; training code that opts
into a known waveform/text shape consumes the corresponding morphology batch.

#### Redundant `Morphology` enum

Implemented for 2.0: remove `Morphology` entirely without a
compatibility alias.

The public `Morphology` enum contains only `AUDIO`, `SPEECH`, and
`SPEECH_GRID`. It has no dispatch, factory, serialization, configuration, or
validation consumer in the repository; outside its export test, no source or
test branches on it. The concrete public contracts already carry the exact
distinction through `AudioBatch`, `SpeechBatch`, `SpeechGridBatch`, and
`SpeechGridView`.

Keeping an unused category enum creates a second vocabulary that future code
could accidentally treat as a task selector. That conflicts with the existing
rule that core APIs do not infer tasks or field layouts from a task enum.

The decision is to remove `Morphology` from the public surface and delete
the enum rather than preserve a tag with no behavior. A future registry or
configuration format that genuinely needs a morphology discriminator should
define it at that boundary with explicit construction semantics.

#### Toy builders on the production API

Implemented for 2.0: remove the three `build_toy_*` helpers from
production code and keep equivalent builders only as test fixtures.

`build_toy_audio_dataset`, `build_toy_speech_dataset`, and
`build_toy_speech_grid` are exported from both `dataset.morphology` and the
top-level `dataset` package. They are not used by application code or examples
in this repository; their only consumers are morphology tests and public-export
tests.

These functions construct synthetic tensors with test-oriented defaults. They
do not define a runtime contract needed to consume real datasets, and exporting
them makes fixture maintenance part of the stable application API.

The decision is to move the toy builders into test fixtures (or private
test support) and remove them from production `__all__`. Focused executable
examples can define their own small samples when needed. The real public
morphology surface remains the batch contracts, collate functions, waveform
preparation/loading helper, and `SpeechGridView`.

#### Duplicate length helper

Implemented for 2.0: keep `SchemaBatch.lengths(field)` as the only
public length entrance and make the free helper private.

The schema-driven batch exposes both:

```python
batch.lengths(field)
field_lengths(batch, field)
```

The method is already the natural typed entrance and is what provider and
materializer code uses. The free function adds no independent operation or
composition benefit; it only makes the implementation helper part of the
top-level public API.

The recommendation is to retain `SchemaBatch.lengths(field)`, make its helper
private inside `collate.py`, and remove `field_lengths` from public exports.
`FieldRef` and `FieldGroup` remain public because callers need them to address
one mask/length field precisely.

## 3. Sources, presets, and dataset resolution

### Status

Implemented for 2.0. Resolution returns physical specs, source registration has
one implementation boundary, built-in source classes are private, and presets
own their semantic parameters and reserved physical options.

### Intended boundary

The three layers have different outputs:

- a source prepares one physical `Spec` and iterates raw rows without guessing
  canonical fields;
- a preset owns one built-in dataset's physical `Spec` defaults and raw-row to
  canonical `Sample` parser;
- resolution converts a `Spec`, preset name, or explicit source shorthand into
  one physical `Spec`; it does not construct a parsed dataset.

The earlier `types` discussion already fixes one part of this boundary:
`Preset.spec()` remains the lazy physical-spec entrance, the preset registry
uses `Preset` keys, and complete registry coverage is enforced by tests rather
than import-time validation.

### Misnamed resolution entrance

Implemented for 2.0: rename `resolve_dataset(...)` to
`resolve_spec(...)` without a compatibility alias.

The public function `resolve_dataset(...)` accepts `str | Preset | Spec`, but
always returns `Spec`. It does not create `AnyDataset`, choose a preset parser,
prepare a source, or expose sample access. Calling the result a resolved dataset
blurs the important distinction between physical source identity and a
canonical parsed dataset.

The actual construction entrances are intentionally different:

```python
spec = resolve_spec("hf://org/data:train")
dataset = AnyDataset.preset(Preset.FLEURS, split="train")
```

The decision is to rename `resolve_dataset` to `resolve_spec` throughout
the public API, implementation, docs, and tests without a compatibility alias.
`Preset.spec()` continues to delegate to the same resolution boundary for
built-in presets. `AnyDataset` may use `resolve_spec()` internally for explicit
source shorthand and `Spec` inputs, while continuing to reject bare preset
inputs that would discard the preset's parser.

### Inconsistent source-prefix resolution

Implemented for 2.0: all built-in shorthand prefixes normalize
through `Source(key)`; only registered extension keys remain strings.

`split_source_prefix(...)` currently hard-codes only `hf://` and `store://`.
Those two produce `Source.HF` and `Source.STORE`, while other built-in prefixes
such as `hf-disk://` and `hf-files://` go through the registered-string branch
and produce plain strings. The values compare equal because `Source` is a
`StrEnum`, but their runtime types and identity checks differ for no semantic
reason.

Prefix resolution should have one algorithm:

1. split the source key before `://`;
2. normalize a key declared by the closed built-in `Source` enum to its enum
   member;
3. otherwise require that the custom string key is registered;
4. parse path/split and construct `Spec`.

This removes the special cases without making the resolver own a second list of
sources. Built-in shorthand always yields a `Source` member; registered
extensions yield their string key. Unknown prefixes still fail explicitly.
The source registry remains the owner of factories and custom shorthand
availability.

### Constructor type contradicts preset behavior

Implemented for 2.0: dataset constructors advertise only
`Spec | str`; preset construction remains exclusive to
`AnyDataset.preset(...)`.

The shared dataset base currently annotates its constructor input as
`str | Preset | Spec`, then immediately rejects every `Preset` value. It also
rejects strings that resolve to preset names, because constructing from only the
preset's physical `Spec` would lose its canonical parser. The runtime rule is
correct, but the type signature advertises an unsupported call.

The construction contracts should be explicit:

- `AnyDataset(spec_or_source: Spec | str, parse_fn=...)` accepts a physical
  `Spec` or an explicit registered-source shorthand such as `hf://...`;
- `AnyDataset.preset(preset, ...)` constructs a built-in canonical dataset with
  its preset parser;
- `Preset.spec(...)` / `resolve_spec(...)` are deliberate ways to request only
  the physical `Spec`.

The decision is to remove `Preset` from `_Base` / dataset constructor
type signatures while retaining the runtime error for untyped callers and bare
preset-name strings. This is a typing correction, not a compatibility alias or
a new constructor path.

### Source registry layout

Implemented for 2.0: merge the registry implementation and public
registration entrance into one `source/registry.py`, using module-owned state
instead of the singleton-style `SourceFactory` class.

The source registry is currently split across two files:

- `_registry.py` owns state, built-in lazy factories, registration, lookup, and
  identity-policy registration;
- `registry.py` contains only a forwarding `register_source(...)` wrapper.

Inside `_registry.py`, `SourceFactory` is not a source factory instance or a
public protocol. It is a classmethod namespace around one process-global dict,
followed by module functions that forward to those classmethods. The module,
class, and wrapper file therefore represent three layers for one registry.

The agreed target is one `source/registry.py`:

- module-level private registry state and a small immutable lazy-factory record;
- public `register_source(...)`;
- private creation/existence helpers used by dataset construction and
  resolution;
- deterministic registration records for built-in sources, still using lazy
  imports so concrete optional source dependencies are not loaded eagerly.

The separate leaf identity-policy state remains necessary because `Spec`
computes physical identity without importing concrete dataset source modules.
One `register_source(...)` call continues to bind the factory and identity
policy before any `Spec` for that key is constructed. This cleanup removes
forwarding layers without changing registration timing or behavior.

### Concrete source implementations on the public API

Implemented for 2.0: remove all six built-in source implementation
classes from the package public surface, retaining only the two source
protocols and `register_source`.

`anydataset.dataset.source` currently exports six built-in implementation
classes: the Hugging Face, Hugging Face disk/files, store, TSV, and sharded-CSV
sources. Repository production paths do not construct these classes directly;
they select a `Source`/source key in `Spec`, and the registry constructs the
implementation lazily. Direct concrete-class imports are limited to tests and a
benchmark script.

The extension contract does not require built-in classes:

```python
class CustomSource:
    def prepare(self, spec: Spec, cache_path: Path): ...

register_source("custom", CustomSource)
```

`DatasetSource`, `DirectDatasetSource`, `ShardingSource`, and `register_source`
are sufficient to define and register third-party physical sources. Exporting every built-in
implementation adds compatibility promises around constructor details and
module layout without providing a different dataset capability.

The decision is to reduce `anydataset.dataset.source.__all__` to those
four extension contracts. Built-in implementations remain private registry
targets in their focused modules and remain independently testable. Built-in
selection continues through `Source`, `Spec`, and shorthand, so this does not
remove any physical source category.

### Preset construction entrances

Concrete preset dataset classes remain public. Unlike concrete source
implementations, they expose useful dataset-specific typed parameters and own
the canonical parser. They complement rather than duplicate the generic
configuration entrance:

- `CommonVoice(...)`, `WMT19(...)`, and the other concrete classes provide
  discoverable Python signatures;
- `AnyDataset.preset(Preset.X, ...)` provides enum/string-driven construction;
- `Preset.X.spec(...)` returns only the physical spec.

#### Common Voice language aliases

Implemented for 2.0: keep only `languages` and remove the singular
and abbreviated aliases without compatibility paths.

`CommonVoice` and its `create_spec()` currently accept three mutually exclusive
parameters for the same selection: `language`, `languages`, and `langs`.
`languages` already accepts either one string or a sequence, so the singular
and abbreviated aliases provide no additional shape or behavior. The
implementation spends extra logic detecting overlap among names that mean the
same thing.

The agreed entrance is only:

```python
CommonVoice(languages="en")
CommonVoice(languages=("zh-CN", "en"))
```

Remove `language` and `langs` without compatibility aliases. Internally,
normalization still produces one ordered tuple, rejects duplicates/empty
values, and preserves the existing single- and multi-language behavior.

#### WMT19 language-pair inputs

Implemented for 2.0: expose only `source_lang` / `target_lang` and
derive the reserved Hugging Face `config_name` internally.

`WMT19` accepts semantic `source_lang` / `target_lang` parameters, but a caller
can also pass the Hugging Face `config_name="de-en"` through `**load_options`.
The implementation then parses both forms and checks that they agree. These are
overlapping entrance variables for one language pair.

The preset will expose only the semantic pair:

```python
WMT19(source_lang=Lang.DE, target_lang=Lang.EN)
Preset.WMT19.spec(source_lang="de", target_lang="en")
```

It then derives the physical source option
`load_options["config_name"] = "de-en"` internally. Passing `config_name` to the
WMT19 preset should be rejected as a reserved physical option rather than
silently treated as a second public entrance. A caller intentionally building a
raw Hugging Face `Spec` can still set `config_name` directly there.

Default `cs -> en` behavior and explicit `Lang | str` normalization remain
unchanged. This removes the pair-string parser and the cross-parameter conflict
logic from the preset.

#### FLEURS locale input

Implemented for 2.0: expose an explicit `locale` parameter and
derive the reserved Hugging Face `config_name` internally.

FLEURS currently reads `config_name` from untyped `**load_options` and uses its
value both to select the Hugging Face configuration and to label
`TextMeta.LANG`. Values such as `en_us` and `fr_fr` are preset-level locale
choices, not generic loader configuration. Hiding the primary dataset choice in
`**load_options` also makes the concrete `Fleurs` signature less discoverable.

The agreed entrance is:

```python
Fleurs(locale="fr_fr")
Preset.FLEURS.spec(locale="fr_fr")
```

The default remains `en_us`. The preset validates one non-empty locale string
and derives the physical Hugging Face `config_name` internally. Passing
`config_name` through extra load options is rejected as a reserved option;
callers constructing a raw Hugging Face `Spec` may still use it directly.

#### Preset-owned physical options

Implemented for 2.0: preset-owned physical load options are reserved
and cannot be overridden through `**load_options`.

`LibriSpeechASR` and `NSynth` currently construct load options in this order:

```python
{"config_name": preset_default, **load_options}
```

This lets an untyped extra option silently replace a physical choice owned by
the preset. FLEURS and WMT19 would reject the same overlap under the decisions
above, while Common Voice already reserves its internally derived `subdirs` and
`root_field`. Presets should have one consistent ownership rule.

The agreed rule is:

- a physical option derived or fixed by a preset is reserved;
- overlap in `**load_options` raises an explicit error instead of overriding or
  being silently ignored;
- if callers need a supported variation, expose a typed preset-level semantic
  parameter and derive the physical option from it;
- raw `Spec` construction remains available for deliberately unsupported
  source configurations.

For the current implementations, `LibriSpeechASR` keeps `config_name="clean"`
and `NSynth` keeps `config_name="instrument"`; both reject an extra
`config_name`. A future LibriSpeech subset feature should be an explicit
parameter rather than an untyped physical override.

## 4. Filtering

### Status

Implemented for 2.0. `DecisionView` owns decision production and inspection,
`SelectionView` is the selected dataset, and legacy filtered-dataset and apply
report surfaces are removed.

### Intended boundary

Filtering materializes one decision per sample in a complete
`DatasetUniverse`. A rule and its decision cache do not copy payloads or shrink
the input of later operations. Selected labels become a `Selection` only at the
consumer boundary, and the selected dataset is always a `SelectionView`.

The public layers should be:

- `FilterRule`: immutable predicate identity and factory;
- `DecisionView`: one rule bound to a dataset factory, responsible for decision
  production, published status, label selection, metrics, and opening readers;
- `SelectionView`: the fixed selected dataset returned by `DecisionView.open()`;
- a private live selection implementation behind `DecisionView.open_live()`;
- `RejectReplaceDataset`: a separate low-reject-rate online replacement safety
  net that does not participate in decision-cache identity.

### Duplicate selected dataset model

Implemented for 2.0: remove `FilteredDataset` as both a public type
and an internal selected-dataset representation.

The newer decision path already follows the dataset selection contract:

```python
decisions = rule.bind(dataset_factory=dataset_factory)
decisions.produce(...)
view = decisions.open()  # SelectionView
```

The historical blocking path instead returns `FilteredDataset`, a second
`MapStyleABC` wrapper that owns selected indexes and directly exposes payloads.
It duplicates `SelectionView`, bypasses the agreed
`DatasetUniverse + Selection -> SelectionView` model, and forces cache metadata,
selection, dataset access, serialization, and generation leases into one class.

The agreed target is to remove `FilteredDataset` as both a public result
type and an internal selected dataset abstraction. Its remaining non-dataset
capabilities move to the object that owns them:

- `DecisionView.select(...)` chooses labels over the same decisions;
- `DecisionView` exposes decision counts and metrics iteration;
- private cache readers own partition files and generation leases;
- `DecisionView.open()` returns the fixed `SelectionView`;
- `DecisionView.open_live()` returns the existing growing selected view.

This does not remove cached filtering or online replacement. It removes only
the second selected-dataset representation.

### Blocking apply convenience

Implemented for 2.0: retain `FilterRule.apply()` as a blocking
convenience and return a `SelectionView`.

Removing `FilteredDataset` does not require removing the useful one-call
workflow. `FilterRule.apply()` can become a blocking composition of the one
decision model:

```python
view = rule.apply(
    dataset_factory=dataset_factory,
    labels="accept",
    device="cpu",
)
# view is SelectionView
```

Semantically it performs:

```text
rule.bind(...) -> produce missing windows until complete -> open()
```

It must use the same `DecisionView` catalog and generation path rather than the
legacy monolithic `FilteredDataset` cache path. Its return type is
`SelectionView`, so it adds workflow convenience without adding a second
dataset abstraction. Callers that need incremental production, live reads,
label reselection, counts, or metrics use `bind()` explicitly and retain the
`DecisionView` handle.

This keeps the common blocking case short while making `bind / produce / open`
the sole semantic implementation. A direct `FilteredDataset(...)` constructor
and its `select_by(...)` API disappear; label reselection is
`DecisionView.select(...).open()`.

### Apply reports

Implemented for 2.0: remove `FilterRule.apply_with_report()` and
`FilterApplyResult`. `DecisionView.produce()` continues to return only
`DecisionStatus`, matching the materialization binding's `produce()`.

The historical `FilterRule.apply_with_report()` returns a `FilterApplyResult`
that bundles a selected dataset with one `FilterApplyReport`. This shape belongs
to the legacy monolithic apply path: fields such as `cache_path`, `logs_dir`,
and `cache_hit` assume that one call corresponds to one filter generation.
Under the agreed decision model, a blocking apply may reuse several published
windows and produce several missing windows, each with its own generation and
runtime outcome. Aggregating those facts into the old singular report would be
ambiguous.

The agreed target is:

- remove `FilterRule.apply_with_report()` and `FilterApplyResult`;
- keep `FilterRule.apply()` focused on returning the selected dataset;
- keep `DecisionView.produce()` focused on coverage and return
  `DecisionStatus`, whether the call produced a missing window or reused
  already-published decisions;
- emit timing, cache-hit, generation, and log-location diagnostics through the
  existing structured runtime logs rather than a second public result object;
- keep durable decision facts such as counts, metrics, and coverage queryable
  from `DecisionView`.

This separates stable API results from operational diagnostics: `open()`
returns data, `produce()` returns coverage, and structured logs describe the
work performed. It also avoids preserving a second convenience method solely
for instrumentation.

The old singular `FilterApplyReport` contract also disappears; there is no
replacement public production-report type.

### Decision counts

Implemented for 2.0: counts belong to `DecisionStatus`,
not to `DecisionView` or the selected dataset.

`FilteredDataset` currently exposes both `counts`, restricted to its selected
labels, and `available_counts`, covering every label in the generation. Moving
both properties directly to `DecisionView` would preserve an avoidable naming
ambiguity. They would also look like cheap immutable properties even though a
live decision catalog can advance and obtaining a consistent result requires
I/O.

The agreed target is to make counts part of the existing status observation:

```python
status = decisions.status()
status.total_samples      # current bound universe
status.completed_samples  # published decisions
status.counts             # label distribution in the published prefix
```

`DecisionStatus.counts` is an immutable mapping aggregated over the same
catalog revision used for `completed_samples`. It always describes every
terminal label, independent of the selected labels. Its values sum to
`completed_samples`. `total_samples` is the current length of the bound
universe; it may increase when the source is explicitly growing.

Do not add `pending_samples`, `selected_samples`, `complete`, or `sealed` to
`DecisionStatus`:

- pending coverage is `total_samples - completed_samples`;
- selected count is derived from `counts` and `DecisionView.labels`, or observed
  directly from the opened selected view;
- `complete` would duplicate zero pending coverage and would be misleading for
  a growing source that is only caught up at this instant;
- source finality belongs to the source or live reader, whose public `sealed`
  property already represents it.

There is no separate `DecisionView.counts` property and no replacement for
`available_counts`. Callers make the I/O and observation boundary explicit by
calling `status()`, and all returned fields describe one catalog observation.

### Decision metrics

Implemented for 2.0: metrics are read only through
`DecisionView.iter_metrics()` with the fixed-prefix, ordering, and index
semantics below.

Metrics describe the complete one-to-one decisions, not the selected payload
dataset. The proposed public read path is therefore:

```python
for row in decisions.iter_metrics():
    use(row.index, row.label, row.metrics)
```

`DecisionView.iter_metrics()` has these semantics:

- it requires that the view was bound with `metrics=True` and otherwise raises
  an explicit error;
- it fixes the currently published contiguous prefix when iteration starts;
- it yields every published decision in bound-universe order, regardless of
  `DecisionView.labels`;
- each row contains the dense index in the bound universe, normalized label,
  and validated JSON metrics mapping;
- window-local stored indexes are translated by the catalog entry's `start`, so
  the public index does not restart at zero for each window;
- private readers pin and release generation leases while streaming each
  window; callers never receive cache paths, metrics paths, manifests, or
  leases.

The returned row should be a small typed public value rather than an untyped
`Mapping[str, Any]`; its exact name belongs to the later public filter-types
discussion. The dense index remains a coordinate within this bound universe,
not a stable lineage identifier. Callers that export across universe versions
must pair it with the dataset identity or resolve the universe's `sample_id`.

The Parquet columns and shard manifests become private persistence details.
`iter_metrics()` remains the supported streaming/export boundary, so changing
physical storage does not force a public API change.

### Cache metadata and provenance

Implemented for 2.0: follow materialization and keep publication
metadata internal. A fixed `open()` reader pins the prefix visible when it is
opened, while `open_live()` follows later publications; neither behavior
introduces a public snapshot object or snapshot ID.

Remove public `FilteredDataset.cache_path`, `metrics_path`, and
`cleanup_filter_generations(path)`. Decision catalog revisions, cache roots,
generation IDs, manifests, retained markers, and leases are persistence and
reader-lifecycle details. Runtime logs may include them for diagnosis, but
ordinary callers do not pass them back into the filtering API.

Writers continue to clean unreferenced and unleased obsolete generations after
publication. Generations referenced by the decision catalog are committed
decision data, analogous to materialized catalog segments, and are not ordinary
generation-cleanup candidates. A future destructive whole-cache purge, if
needed, belongs to a separate cache-maintenance facade rather than
`DecisionView`.

### Growing reader type

Implemented for 2.0: filtering and materialization share one public
`LiveMapStyleABC` return contract and keep their concrete growing readers
private.

`DecisionView.open_live()` currently annotates and returns a filter-specific
`LiveDecisionView`, which mostly forwards map-style operations, `wait_until()`,
`sealed`, and resource cleanup to a private live selection. Materialization has
the same growing-reader behavior but returns a different internal
`LiveSegmentDataset` through the broad `MapStyleABC` type. The behavior is
shared, while the concrete classes reflect persistence implementations.

The proposed target is one public dataset-level contract:

```python
class LiveMapStyleABC(AppendOnlyMapStyleABC):
    @property
    def sealed(self) -> bool: ...

    def wait_until(self, count: int, *, timeout: float | None = None) -> None: ...

    def close(self) -> None: ...
```

Both `DecisionView.open_live()` and a READ binding's `open_live()` return
`LiveMapStyleABC`. Their catalog polling, selection composition, blocking
indexing, and resource ownership stay in private implementations. Remove the
public filter-specific `LiveDecisionView`; do not make `LiveSegmentDataset` or
`_LiveSelectionView` public either.

This is distinct from `DecisionStatus`: `sealed` controls a live reader's wait
and end-of-stream behavior, while status reports only current decision
coverage. Fixed `open()` results remain ordinary fixed map-style datasets.

### Public filter support types

Implemented for 2.0: keep the three filter extension contracts and two
predicate value contracts below; remove public `DatasetFactory` and
`FilterApplyKwargs`.

The filter package currently exports both real extension contracts and typing
aliases created only to shorten internal signatures. The proposed public set is:

- `FilterPredicate`: the scalar `Sample -> FilterOutput` callable contract;
- `BatchFilterPredicate`: the runtime-checkable optional `call_batch()`
  extension used by execution;
- `FilterFactory`: the zero-argument, worker-safe predicate construction
  boundary;
- `FilterLabel` and `FilterDecision`: predicate input/output value contracts.

Keep these because callers implement or annotate them and the runtime behavior
depends on the factory and batch-predicate boundaries.

Remove `DatasetFactory` from `anydataset.filter`. It is only
`Callable[[], MapStyleABC]`, is independently redefined by materialization and
store internals, and does not become a filter concept merely because a filter
method accepts one. Public methods can annotate the callable directly; a future
shared dataset-factory protocol should live under `dataset` only if it gains
behavior beyond this alias.

Remove public `FilterApplyKwargs`. After `apply_with_report()` disappears the
name is stale, and callers do not exchange this mapping as a runtime value. Use
explicit keyword parameters on `FilterRule.apply()` and
`DecisionView.produce()` so signatures, documentation, and validation expose
the actual execution options. Private option normalization may still use an
internal `TypedDict` without making it part of the API.

### Metrics record

Implemented for 2.0: `iter_metrics()` yields typed
`DecisionRecord(sample_id, label, metrics)` values and does not persist or
return the redundant dense index.

The current metrics mapping exposes a dense `index`, normalized `label`, and
metrics payload. Under the agreed `DecisionView.iter_metrics()` contract, rows
always cover the published prefix from index zero in bound-universe order. The
dense index is therefore just the iterator position and can be recovered with
`enumerate()`; it is not stable lineage.

The proposed public value is:

```python
@dataclass(frozen=True)
class DecisionRecord:
    sample_id: str
    label: str
    metrics: Mapping[str, JsonValue]
```

`iter_metrics()` resolves `sample_id` through the bound `DatasetUniverse` and
yields `DecisionRecord` values. This makes database or object-store exports
self-identifying across stages and universe versions. A caller that also needs
the current dense coordinate writes:

```python
for index, record in enumerate(decisions.iter_metrics()):
    ...
```

`DecisionRecord.label` is always the normalized string label, unlike
`FilterDecision.label`, which accepts the broader predicate-output forms. The
record exists only when metrics were enabled; decision membership without
metrics remains available through counts and the opened selection rather than
a second all-decision row iterator.

### Rule module

Implemented for 2.0: merge `api.py` and `rules.py` into `rule.py`
and remove the two legacy runtime compatibility modules.

After removing `FilteredDataset`, `_FilterCache`, apply-result wrappers, and
their factories, `filter/api.py` no longer represents a broad API boundary. Its
only core public abstraction is `FilterRule`. The separate `filter/rules.py`
contains the label normalization and rule identity helpers used directly by
that abstraction and its persistence.

The proposed target is:

- replace `api.py` and `rules.py` with one `rule.py` containing `FilterRule`
  plus its strongly coupled label and identity helpers;
- keep predicate/value contracts in `types.py` rather than moving them into the
  rule implementation;
- remove `runtime/factory.py` and `runtime/serialization.py`, whose only purpose
  is compatibility construction and pickle restoration for
  `FilteredDatasetFactory` and `_FilterCache`;
- export `FilterRule` from `filter.__init__` through `rule.py`; callers never
  depend on the concrete module path.

This is a responsibility-based merge, not a size-based one: one file owns rule
declaration, normalization, and semantic identity, while decision production,
cache execution, and online replacement remain separate boundaries.

### Decision module

Implemented for 2.0: keep public orchestration in `decision.py` and
move private catalog and selection responsibilities to `_catalog.py` and
`_selection.py`.

`decision.py` currently combines three stable responsibilities: the public
producer/reader orchestration, append-only catalog persistence, and translation
of catalog partitions into fixed or growing selections. Those responsibilities
are used in one direction and can be separated without exposing more API.

The proposed layout is:

- `decision.py`: public `DecisionView` and `DecisionStatus`, blocking
  `apply()` composition support, production orchestration, and metrics reading;
- `_catalog.py`: private catalog entry/schema types, contract identity,
  validation, load/publish, generation references, and source-window coverage;
- `_selection.py`: private lazy decision index plus fixed and growing
  `Selection` implementations; absorb the existing tiny `selected_index()`
  helper here;
- the shared dataset-level private live view composes the growing decision
  selection, so no filter-specific public live wrapper remains.

The dependency direction is `decision -> _selection -> _catalog`, with runtime
execution and cache storage below the catalog. `_catalog.py` does not import
`DecisionView`, and `_selection.py` does not produce decisions. This keeps the
public orchestration readable while allowing producer and reader paths to share
one catalog implementation.

Do not split `_SegmentWindow` or individual catalog helpers into one-class
files. They stay with the layer whose contract they implement.

### Cache and runtime direction

Implemented for 2.0: enforce the one-way runtime-to-cache dependency
and apply the execution/writer module renames below.

The cache and runtime subpackages mostly have valid boundaries today:
identity, immutable generation lifecycle, resume fragments, and Parquet storage
are different persistence concerns; predicate collection and asynchronous
writing are different execution concerns. They should not be merged merely to
reduce file count.

One dependency is reversed: `cache/ready.py` contains `write_cache()`, which
imports `runtime/resume_writer.py`, while `runtime/apply.py` imports cache
readiness. Cache persistence therefore knows how predicate execution is
assembled.

The proposed target is:

- cache modules own identity/path derivation, generation publication and
  leases, readiness validation, manifests/index readers, and resume-fragment
  persistence;
- runtime modules own predicate sessions, device/worker collection, execution
  options, fragment writing/replay orchestration, publication logging, and the
  decision-window execution call;
- move `write_cache()` and cache hit/miss/publication logging out of
  `cache/ready.py` into the runtime execution layer;
- rename `runtime/apply.py` to `runtime/execution.py`, because it executes one
  decision window and is also used by blocking `FilterRule.apply()` rather than
  representing the public apply API itself;
- absorb the small `runtime/options.py` defaults and validation into
  `runtime/execution.py` after public methods gain explicit keyword parameters;
- rename `runtime/resume_writer.py` to `runtime/writer.py`; it owns the normal
  fragment write/replay pipeline, not a separate resume-only feature;
- keep `runtime/collect.py` and cache `identity.py`, `generations.py`,
  `ready.py`, `resume.py`, and `storage.py` as cohesive implementation
  boundaries.

The resulting dependency direction is:

```text
decision -> runtime.execution -> runtime.collect / runtime.writer -> cache
```

Cache modules never import runtime modules. Publication primitives may accept
callbacks or completed data, but they do not construct workers or run a
predicate.

### Filtering documentation migration

Implemented for 2.0: perform the documentation and example
migration in the same change set as the filtering source cleanup.

After the source migration, update all filtering documentation, examples, and
runtime messages in one pass. The current material still describes the removed
`FilteredDataset` surface, physical cache paths, `apply_with_report()`, and
`select_by()`.

The replacement documentation contract is:

- blocking selection: `rule.apply(...) -> SelectionView`;
- incremental production: `rule.bind(...) -> DecisionView`, repeated
  `produce()` calls, then `open()` or `open_live()`;
- label counts: `decisions.status().counts` and its total/completed sample
  fields;
- metrics: `decisions.iter_metrics()` yielding `DecisionRecord`;
- reselection: `decisions.select(...).open()`;
- growing readers: the shared `LiveMapStyleABC` contract;
- operational details: structured logs, never cache paths or report objects.

The blocking examples that need metrics should use an explicit `DecisionView`
and drive production to the current source total before iterating records. The
ordinary blocking examples should not imply that the returned `SelectionView`
also owns rule metadata or metrics files.

Update `docs/public_api.md` to remove `FilteredDataset`, apply reports, and
path-based cleanup, and to list `DecisionRecord` and `LiveMapStyleABC`. Update
`docs/filter_cache.md`, `docs/features/03_filtering.md`,
`docs/online_filter.md`, quality docs, and example summaries together so no
document teaches an API that the source cleanup has removed. Replace
`RejectReplaceDataset` references to cached `FilteredDataset` partitions with
the offline `DecisionView.open()` / `SelectionView` path.

## 5. Store and materialization

### Status

Implemented for 2.0. Store exposes the three generic materialization modes and
keeps task-specific translation schema and orchestration outside the store
facade.

### Intended boundary

The store owns durable physical data and generic materialization mechanics:
part and payload writing, manifest publication, fixed and growing readers,
materialization status, integrity checks, migrations, and retained-file
maintenance. It does not own task-specific schemas, language policy, provider
selection, or a business workflow merely because that workflow writes samples.

The internal materialization engine supports three generic operations:

- the internal view engine writes one derived view while retaining the existing
  sample contract;
- the internal modality engine writes one derived modality item with its view and
  role rules;
- the internal sample engine writes a complete output sample produced by a
  sample-level provider.

These are distinct materialization modes, not aliases for task names. Their
provider protocols and `MaterializationStatus` remain public through
`anydataset.store`; callers use permission-bound bindings, while part,
fragment, manifest, payload, and commit helpers stay private.

### Translation-specific facade

Implemented for 2.0: remove the store-level public
`TranslationMaterializer`, `translation_schema()`, and
`translation_source_schema()`.

The removed translation facade only preconfigured the internal sample engine
with `TextView.TEXT`, source/target roles, and canonical text requirements. It
does not add a storage mode or a commit invariant. The complete machine
translation workflow already belongs to `anydataset.translation`, so keeping
this wrapper in store makes a business operation look like a fourth generic
store primitive.

The target is:

- move the translation schema helpers next to the translation workflow as
  private helpers;
- make `TranslationBranch` expose high-level `open()`, `open_live()`,
  `open_complete()`, `status()`, and `produce()` methods backed by a
  permission-bound `MaterializedSampleBinding`;
- keep translation provider selection and branch policy in
  `anydataset.provider` / `anydataset.translation`;
- update the store public API, translation docs, examples, and tests in the
  same source change set, with no compatibility alias for the removed wrapper.

This preserves the machine-translation behavior while making the store API
describe physical capabilities rather than downstream tasks.

## 6. Providers and provider service

### Status

Implemented for 2.0. Generic provider protocols, built-in model adapters, and
provider process services retain separate public ownership boundaries.

### Three-layer provider boundary

The provider system has three different contracts that should remain visible
as three different layers:

1. `anydataset.view` owns the generic scalar and batch protocols:
   `ViewProvider`, `ModalityProvider`, `SampleProvider`, and their batch forms.
   Store materializers consume these protocols, and concrete providers satisfy
   them structurally. No model module creates a competing protocol alias.
2. `anydataset.provider` owns built-in model adapters and domain helpers:
   translation providers, TTS and ASR adapters, source-reference composition,
   and named audio-tokenizer bindings. It may expose a provider-specific
   factory when model construction or device routing is part of that domain.
3. `anydataset.provider_service` owns process isolation and remote execution:
   `ProviderServer`, remote provider/filter factories, lifecycle, and error
   transport. The provider service does not select models or define their
   output semantics.

The top-level `provider_service.py` remains the deliberate public facade.
`provider/service.py` contains its implementation, while `_protocol.py`,
`_transport.py`, and `_server.py` remain private wire and lifecycle modules.
Store and filter code depend on the public remote factories and generic
protocols, not on the private service implementation.

### Audio provider helper

`provider/abc.py` is not a second public provider API. Its `AudioProvider`
base class only shares waveform/file loading, batch padding, and audio-input
validation between model adapters such as the audio tokenizer and ASR
providers. It should be removed from `anydataset.provider.__all__` and kept
private to those adapters; the generic output contract continues to come from
`anydataset.view`.

The tokenizer registry follows the earlier types decision: it lives at the
provider integration boundary, binds names to existing canonical `AudioView`
contracts, rejects duplicate names, and never stores a loaded model or device
object. A resolved binding must be explicit before worker creation so the
provider service and materializer remain spawn-safe.

### Public API migration

After the source cleanup, update provider imports, public API tests, provider
service documentation, and quality examples together. The migration must
replace codec-generic names in new documentation with tokenizer terminology,
while preserving model identities such as `BiCodecProvider` and persisted
`AudioView` values. No provider service wire class or private audio helper is
added as a public compatibility alias.

## 7. Quality rules

### Status

Implemented for 2.0. Quality owns rule policy and structured inspection while
filtering owns predicate execution, decisions, and persistence.

### Intended boundary

Quality is a semantic rule library above filtering. It reads canonical
`Sample` values, computes domain metrics and findings, and returns the
`FilterDecision` value consumed by `FilterRule`. It does not load datasets,
choose source fields, manage decision caches, start provider servers, or
publish selections.

The package keeps four cohesive responsibilities:

- `quality.text` contains single-text profiles and atomic text rules;
- `quality.translation` contains source/target pair rules and translation
  profiles;
- `quality.speech` contains audio/text evaluation and speech profiles;
- `quality.rules` contains named rule composition and the `accept` /
  `review` / `reject` transition policy.

`quality._text` remains private shared parsing and metric mathematics. Model
backends and audio decoders enter through injected evaluator/provider
protocols, so the quality package stays usable with local or remote providers.

### Public composition surface

Implemented for 2.0: remove `QualityRule` from the public quality
API. It is only a callable alias for the generic `FilterPredicate` concept
already owned by `anydataset.filter`, and keeping both names makes the same
execution contract appear to belong to two modules.

Retain:

- `Rule`, the immutable named value that associates a human-readable rule name
  with one predicate;
- `QualityChain`, the only cross-rule executor and label-transition owner;
- `QualityLabel`, the normalized quality label vocabulary;
- concrete rule and profile classes exported from `anydataset.quality` and
  their focused submodules.

`QualityChain` may continue to use optional `call_batch()` when a predicate
implements the filter batch contract. It must preserve input order, validate
one output per sample, and emit nested per-rule metrics through
`FilterDecision`; metrics persistence remains entirely in filtering.

### Documentation migration

Update quality docs and examples with the filtering source migration. Replace
codec-generic speech examples with tokenizer terminology, remove references to
`FilteredDataset`, `apply_with_report()`, and physical cache paths, and show
`DecisionView` / `SelectionView` plus `DecisionRecord` where inspection is
needed. No quality rule gains a direct cache or dataset API.

## 8. Machine translation orchestration

### Status

Implemented for 2.0. The public translation workflow and persisted identities
are unchanged; catalog, dataset-adapter, and branch-execution responsibilities
now live behind the facade in private modules.

### Public facade

`anydataset.translation` remains the public workflow boundary. It owns
`machine_translation()`, `MachineTranslation`, `TranslationSource`, and
`TranslationBranch`, including source/branch registration, explicit sealing,
production, status, and fixed/live opening. These objects describe the
append-only language-branch workflow; they do not expose catalog files,
process pipes, or materializer internals.

The public workflow keeps the current invariants:

- source factories are replayable and are bound to one physical source ID;
- only the current source may grow or add branches;
- branch output is qualified by source and branch identity;
- branch production uses a permission-bound sample binding and injected
  `TranslationProviderFactory`;
- `open()` observes a fixed committed prefix, while branch `open_live()` is the
  growing reader contract already shared with materialization.

### Private responsibility split

The implementation is split by stable responsibility without adding new public
concepts:

- a private catalog module owns `_SourceCatalog`, branch/source catalog schema,
  file locking, parsing, validation, publication, and persisted sealing state;
- a private dataset module owns `_DatasetAdapter`, source-role projection,
  translation request construction, qualified sample IDs, and replayable
  dataset-factory adapters;
- a private execution module owns assignment normalization, device resolution,
  concurrent branch processes, result collection, and worker error handling;
- `translation.py` retains only public orchestration plus small helpers that
  directly define those public methods.

No private module constructs a provider model or implements store commit
logic. Catalog state is durable workflow metadata, not a snapshot of the
source payload and not a replacement for materialization status.

### Documentation migration

Update `docs/machine_translation.md`, public API references, examples, and
tests in the same change set. Replace `TranslationMaterializer` mentions with
the configured sample binding; keep source/branch lifecycle and
concurrency semantics explicit, and do not document private catalog paths or
worker handles.

## 9. Runtime and I/O infrastructure

### Status

Implemented for 2.0. `Runtime` remains the only application-facing runtime
configuration. The narrow `Devices` / `resolve_devices(...)` contract lets
callers freeze device selection before process or location-specific routing;
device lifecycle helpers remain private. Reusable locking lives under private
`_io`, and workflow-specific cache and publication state stays with its owning
package.

### Public runtime boundary

`anydataset.runtime.Runtime` is the only application-facing runtime
configuration type. It describes process start methods and whether device
state is local or owned by an explicitly managed provider server. Public
`resolve_devices(...)` maps an explicit device selection, including `"auto"`,
to concrete visible device names without constructing providers or starting
workers. Neither API selects datasets or publishes materialized data.

All worker, device-lifecycle, resume, progress, performance, OOM, sharding, and
background-write helpers remain under private `anydataset._runtime` modules.
Their current responsibility-oriented files are retained; a further split is
justified only by a real dependency or independently stable contract, not by
line count.

### Private I/O boundary

`anydataset._io` owns generic persistence primitives that have no dataset,
filter, or task semantics:

- atomic file and directory replacement;
- Parquet row and column helpers;
- bounded shard buffering;
- cross-process file locking.

Move the reusable `FileLock` and `FileLockError` implementation out of the
source-cache module into a private `_io` locking module. Source preparation
cache code, filter decision caches, materialization catalogs, and translation
catalogs may depend on that primitive, but the lock itself does not know their
schemas or cleanup policy.

`anydataset.cache` retains only source preparation cache concerns such as
`anydataset_home()`, `CacheManager`, and `CacheManifest`. Filter and
materialization cache identities, generations, manifests, and leases remain
inside their owning private packages. No cache path or I/O helper becomes a
new public application namespace.

### Final migration gate

The source cleanup should be implemented only after the corresponding public
API tests, documentation, examples, runtime messages, and migration notes are
updated in the same change set. The implementation must preserve persisted
canonical sample and store formats unless a section above explicitly calls
for a schema version or migration.

Verification gates are:

- public `__all__` and import-boundary tests cover removals and retained names;
- focused tests cover registry duplicate/conflict behavior, provider spawn
  construction, materializer modes, decision status/metrics, and translation
  catalog recovery;
- `git diff --check` passes for all documentation changes;
- the full test suite is run after source edits, with any environment-only
  failures recorded rather than hidden.
