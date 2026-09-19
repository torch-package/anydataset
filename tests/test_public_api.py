from __future__ import annotations

import json
import subprocess
import sys

import anydataset
import anydataset.dataset as dataset
import anydataset.dataset.audit as dataset_audit
import anydataset.dataset.source as source
import anydataset.filter as filter_api
import anydataset.provider as provider
import anydataset.provider_service as provider_service
import anydataset.quality as quality
import anydataset.presets as presets
import anydataset.runtime as runtime
import anydataset.store as store
import anydataset.types as any_types
import pytest


def _assert_public_all(
    module, expected: list[str], *, private_allowed: set[str] | None = None
) -> None:
    private_allowed = private_allowed or set()
    assert module.__all__ == expected
    for name in module.__all__:
        assert hasattr(module, name), name
        if name not in private_allowed:
            assert not name.startswith("_"), name


def _assert_not_exported(module, names: list[str]) -> None:
    for name in names:
        assert name not in module.__all__
        assert not hasattr(module, name), name


def test_top_level_public_api_boundary() -> None:
    _assert_public_all(
        anydataset,
        [
            "AnyDataset",
            "AuditedCollate",
            "AuditedMapDataset",
            "CostBucketError",
            "CostContext",
            "CostFailure",
            "CostIdentity",
            "CostManifest",
            "CostManifestMismatch",
            "CostProducerCancelled",
            "CostProducerError",
            "CostProducerPhase",
            "CostProducerStatus",
            "CostProductionError",
            "CostReader",
            "CostReaderStatus",
            "CostReaderWaitEvent",
            "CostReuse",
            "CostSpec",
            "CostScopeError",
            "CostSource",
            "CostStageStats",
            "FilterRule",
            "IterableAnyDataset",
            "Lang",
            "LengthBucketStatus",
            "LengthBucketTelemetry",
            "ManifestCostSource",
            "StreamingCostAdapter",
            "StreamingCostError",
            "StreamingCostFailure",
            "StreamingCostStatus",
            "StreamingMapWindow",
            "StreamingQueueFull",
            "StreamingSampleExpired",
            "PlanShortfall",
            "LocalShardScope",
            "JsonlAuditSink",
            "audit_close",
            "MachineTranslation",
            "Preset",
            "Source",
            "Spec",
            "TranslationBranch",
            "TranslationSource",
            "__version__",
            "anydataset_cost_home",
            "anydataset_home",
            "audit_collate",
            "audit_collective",
            "audit_dataset",
            "audit_directory",
            "audit_enabled",
            "audit_event",
            "audit_flush",
            "audit_flush_interval",
            "audit_keep_steps",
            "machine_translation",
            "register_source",
            "remap_lang",
            "resolve_spec",
        ],
        private_allowed={"__version__"},
    )
    _assert_not_exported(
        anydataset,
        [
            "has_source",
            "create_source",
            "source_exists",
            "DatasetWriter",
            "CostProducer",
            "SubprocessCostProducer",
            "run_cost_producer",
            "CostFallbackStats",
            "read_store_dataset",
            "resolve_dataset",
        ],
    )


def test_internal_audited_loader_is_not_in_audit_module_all() -> None:
    assert "AuditedDataLoader" not in dataset_audit.__all__


def test_source_public_api_boundary() -> None:
    _assert_public_all(
        source,
        [
            "DatasetSource",
            "DirectDatasetSource",
            "ShardingSource",
            "register_source",
        ],
    )
    _assert_not_exported(
        source,
        [
            "FSD50KSource",
            "FSD50KDataset",
            "HuggingFaceDiskSource",
            "HuggingFaceFilesSource",
            "HuggingFaceSource",
            "ShardedCsvSource",
            "ShardedCsvDataset",
            "StoreSource",
            "TsvSource",
            "TsvDataset",
            "SourceFactory",
            "prepare_hf",
            "prepare_hf_disk",
            "for_source",
            "has_source",
            "create_source",
            "source_exists",
        ],
    )


def test_types_public_api_boundary() -> None:
    _assert_public_all(
        any_types,
        [
            "AudioItem",
            "AudioMeta",
            "AudioReq",
            "AudioView",
            "FileBytes",
            "ImageItem",
            "ImageMeta",
            "ImageReq",
            "ImageView",
            "Item",
            "ItemTransform",
            "Lang",
            "Modality",
            "Meta",
            "Preset",
            "Reference",
            "Requirement",
            "Role",
            "Sample",
            "Schema",
            "SemanticAcousticView",
            "SemanticGlobalView",
            "Source",
            "SourceKey",
            "Spec",
            "TextItem",
            "TextMeta",
            "TextReq",
            "TextView",
            "Transforms",
            "View",
            "item",
            "remap_lang",
        ],
    )
    assert any_types.SemanticAcousticView.__required_keys__ == frozenset(
        {"semantic", "acoustic"}
    )
    assert any_types.SemanticGlobalView.__required_keys__ == frozenset(
        {"semantic", "global"}
    )


def test_presets_public_api_boundary() -> None:
    _assert_public_all(
        presets,
        [
            "AIShell1",
            "AIShell3",
            "CIFAR10",
            "CommonVoice",
            "CoVoST2",
            "CVSST",
            "Emilia",
            "ESC50",
            "FSD50K",
            "Fleurs",
            "GigaSpeech",
            "HiFiTTS2",
            "LibriSpeechASR",
            "LibriTTS",
            "LJSpeech",
            "MNIST",
            "NSynth",
            "SeedTTS",
            "TEDLIUM",
            "UniST",
            "VCTK",
            "VoxPopuli",
            "WenetSpeech",
            "WenetSpeech4TTS",
            "YODAS",
            "YODASArchive",
            "YODASCatalog",
            "WMT19",
        ],
    )
    _assert_not_exported(presets, ["preset_spec", "create_map_preset"])


def test_presets_load_concrete_modules_lazily() -> None:
    code = """
import json
import sys
import anydataset.presets as presets

prefix = "anydataset.presets."
before = sorted(
    name for name in sys.modules
    if name.startswith(prefix) and name != f"{prefix}registry"
)
presets.MNIST
after = sorted(
    name for name in sys.modules
    if name.startswith(prefix) and name != f"{prefix}registry"
)
print(json.dumps({"before": before, "after": after}))
"""
    output = subprocess.check_output([sys.executable, "-c", code], text=True)
    loaded = json.loads(output)

    assert loaded["before"] == []
    assert loaded["after"] == ["anydataset.presets.mnist"]


def test_dataset_public_api_boundary() -> None:
    _assert_public_all(
        dataset,
        [
            "AppendOnlyMapStyleABC",
            "AnyDataset",
            "AudioBatch",
            "AudioWaveformView",
            "BatchSampleIdentity",
            "CostBatching",
            "CostBucketError",
            "CostContext",
            "CostFailure",
            "CostIdentity",
            "CostManifest",
            "CostManifestMismatch",
            "CostProducerCancelled",
            "CostProducerError",
            "CostProducerPhase",
            "CostProducerStatus",
            "CostProductionError",
            "CostReader",
            "CostReaderStatus",
            "CostReaderWaitEvent",
            "CostReuse",
            "CostSpec",
            "CostScopeError",
            "CostSource",
            "CostStageStats",
            "DatasetUniverse",
            "DatasetGrowth",
            "DecisionSet",
            "FieldGroup",
            "FieldRef",
            "IterableAnyDataset",
            "IndexSelection",
            "IncrementalSelection",
            "IndexIdentity",
            "LengthBucketOrder",
            "LengthBucketStatus",
            "LengthBucketTelemetry",
            "PlanShortfall",
            "LoadingPlan",
            "AuditFields",
            "AuditSink",
            "AuditedCollate",
            "AuditedMapDataset",
            "BatchReporter",
            "JsonlAuditSink",
            "audit_close",
            "audit_collate",
            "audit_collective",
            "audit_dataset",
            "audit_directory",
            "audit_enabled",
            "audit_event",
            "audit_flush",
            "audit_flush_interval",
            "audit_keep_steps",
            "audit_worker_init",
            "set_audit_step",
            "LiveMapStyleABC",
            "LocalShardScope",
            "MapStyleABC",
            "ManifestCostSource",
            "StreamingCostAdapter",
            "StreamingCostError",
            "StreamingCostFailure",
            "StreamingCostStatus",
            "StreamingMapWindow",
            "StreamingQueueFull",
            "StreamingSampleExpired",
            "MissingSampleIdsError",
            "SampleIdLookupUnavailableError",
            "NamespacedConcatDataset",
            "OrderedIndexView",
            "SampleIdentity",
            "SchemaBatch",
            "Selection",
            "SelectionView",
            "DatasetSegment",
            "SegmentedDataset",
            "SpeechBatch",
            "SpeechGridBatch",
            "SpeechGridView",
            "StaticSelection",
            "UnknownDecisionError",
            "UniverseIdentity",
            "audio_collate",
            "collate_fn",
            "load_audio_file",
            "prepare_audio",
            "speech_collate",
            "speech_grid_collate",
            "select_sample_ids",
        ],
    )
    _assert_not_exported(
        dataset,
        [
            "Batch",
            "CostProducer",
            "CostFallbackStats",
            "Morphology",
            "build_toy_audio_dataset",
            "build_toy_speech_dataset",
            "build_toy_speech_grid",
            "field_lengths",
            "speech_grid_batch",
            "SubprocessCostProducer",
            "run_cost_producer",
        ],
    )


def test_filter_public_api_boundary() -> None:
    _assert_public_all(
        filter_api,
        [
            "BatchFilterPredicate",
            "BoundFilterPipeline",
            "BoundSelection",
            "DecisionRecord",
            "DecisionSource",
            "DecisionStatus",
            "DecisionView",
            "FilterDecision",
            "FilterFactory",
            "FilterLabel",
            "FilterPipeline",
            "FilterPredicate",
            "FilterRule",
            "FilterStage",
            "MaxAudioDuration",
            "RejectReplaceDataset",
            "all_of",
            "PreparedBatchFilterPredicate",
        ],
    )
    _assert_not_exported(
        filter_api,
        [
            "DatasetFactory",
            "FilterApplyKwargs",
            "FilterApplyReport",
            "FilterApplyResult",
            "FilteredDataset",
            "cleanup_filter_generations",
            "filter_identity",
            "filter_path",
        ],
    )


def test_quality_public_api_boundary() -> None:
    _assert_public_all(
        quality,
        [
            "BatchScorer",
            "Bicleaner",
            "BicleanerAIScorer",
            "PreparedBatchScorer",
            "ChineseGEC",
            "QualityChain",
            "QualityLabel",
            "QualityOutcome",
            "RejectDisposition",
            "ReviewAuthority",
            "Rule",
            "Scorer",
            "SpeechQuality",
            "SpeechQualityProfile",
            "TextAcceptability",
            "TextFinding",
            "TextInspection",
            "TextQuality",
            "TextQualityProfile",
            "TranslationFinding",
            "TranslationInspection",
            "TranslationQuality",
            "TranslationQualityProfile",
        ],
    )
    _assert_not_exported(quality, ["QualityRule"])


def test_runtime_public_api_boundary() -> None:
    _assert_public_all(
        runtime,
        [
            "AutoStartMethod",
            "Devices",
            "ProducerCancelled",
            "ProducerError",
            "ProducerHandle",
            "ProducerPhase",
            "ProducerStatus",
            "Runtime",
            "resolve_devices",
        ],
    )


def test_store_public_api_boundary() -> None:
    _assert_public_all(
        store,
        [
            "DatasetWriter",
            "BatchModalityProvider",
            "BatchModalityTransform",
            "BatchOutput",
            "BatchSampleProvider",
            "BatchViewProvider",
            "BatchViewTransform",
            "FunctionModalityProvider",
            "FunctionViewProvider",
            "MaterializationStatus",
            "MaterializedViewAccess",
            "MaterializedModalityBinding",
            "MaterializedSampleBinding",
            "MaterializedViewBinding",
            "ItemMetadataPatch",
            "MetadataMismatch",
            "MetadataPatchSummary",
            "StoreFilesInUseError",
            "StoreInfo",
            "cleanup_store_files",
            "lease_store_files",
            "inspect_store",
            "migrate_store",
            "patch_item_metadata",
            "pack_materialization_segments",
            "pack_materializer_fragments",
            "ModalityProvider",
            "ModalityTransform",
            "Provider",
            "rebuild_store_payload_indexes",
            "SampleProvider",
            "validate_store_payloads",
            "validate_store_view_payloads",
            "ViewMaterializationOptions",
            "ViewProvider",
            "ViewTransform",
            "WritePermissions",
        ],
    )
    _assert_not_exported(
        store,
        [
            "read_store_dataset",
            "read_store_manifest",
            "StoreDataset",
            "DatasetManifest",
            "STORE_SCHEMA_VERSION",
            "DatasetPartWriter",
            "DatasetFragmentWriter",
            "commit_store_parts",
            "commit_store_fragments",
            "sample_manifest_writer",
            "read_view_manifest",
            "payload_groups",
            "TranslationMaterializer",
            "translation_schema",
            "translation_source_schema",
            "ModalityMaterializer",
            "SampleMaterializer",
            "ViewMaterializer",
        ],
    )


def test_store_write_permissions_contract() -> None:
    permissions = store.WritePermissions(file=0o640, directory=0o2750)

    assert permissions.file == 0o640
    assert permissions.directory == 0o2750
    assert permissions.to_dict() == {"file": 0o640, "directory": 0o2750}


@pytest.mark.parametrize("file_mode", (0o000, 0o200, 0o400, 0o500))
def test_store_write_permissions_require_owner_read_write(file_mode: int) -> None:
    with pytest.raises(ValueError, match="file must include owner permissions 0o600"):
        store.WritePermissions(file=file_mode, directory=0o700)


@pytest.mark.parametrize("directory_mode", (0o000, 0o100, 0o300, 0o500, 0o600))
def test_store_write_permissions_require_owner_directory_access(
    directory_mode: int,
) -> None:
    with pytest.raises(
        ValueError,
        match="directory must include owner permissions 0o700",
    ):
        store.WritePermissions(file=0o600, directory=directory_mode)


def test_provider_public_api_boundary() -> None:
    _assert_public_all(
        provider,
        [
            "AudioTokenizerProvider",
            "AudioTokenizerSpec",
            "AudioTokenizerStreamSpec",
            "BiCodecProvider",
            "CosyVoiceTTSProvider",
            "GLM4Provider",
            "LongCatProvider",
            "MossTTSProvider",
            "OpusEncoder",
            "PairedCosyVoiceTTSProvider",
            "PinnedAudioTokenizerFactory",
            "QwenTTSProvider",
            "SourceReferenceTTSBackend",
            "SourceReferenceTTSProvider",
            "SparkTTSProvider",
            "TranslationBackend",
            "TranslationProvider",
            "TranslationProviderFactory",
            "WhisperASRProvider",
            "WaveformFileEncoder",
            "WaveformToFileProvider",
            "audio_view_for_tokenizer",
            "translation_request",
        ],
    )
    _assert_not_exported(
        provider,
        [
            "AudioProvider",
            "ProviderServer",
            "RemoteProviderFactory",
        ],
    )


def test_provider_service_public_api_boundary() -> None:
    _assert_public_all(
        provider_service,
        [
            "ProviderServer",
            "ProviderServiceDescriptor",
            "RemoteFilterFactory",
            "RemoteFilterPredicate",
            "RemoteProvider",
            "RemoteProviderError",
            "RemoteProviderFactory",
        ],
    )
    _assert_not_exported(
        provider_service,
        [
            "_ProviderCommand",
            "_ProviderError",
            "_ProviderRequest",
            "_ProviderResponse",
            "_ProviderServerConfig",
            "_provider_error",
            "_serve_connection",
            "_accept_connection",
        ],
    )
