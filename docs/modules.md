# 模块与调用方式

本文按调用任务列出 anydataset 的公共模块。只依赖这里列出的 import path；带 `_` 的模块、
store manifest/part/payload helper 和 provider wire protocol 都是内部实现。

## 快速选择

| 需求 | 公共模块 | 主要入口 |
| --- | --- | --- |
| 构造数据集或 machine translation workflow | `anydataset` | `AnyDataset.preset`、`resolve_spec`、`machine_translation` |
| 读写 canonical sample/item/schema | `anydataset.types` | `Sample`、`AudioItem`、`TextItem`、`Role`、`Modality`、`*View`、`*Meta` |
| 使用具体内置数据集参数 | `anydataset.presets` | `CommonVoice`、`WMT19`、`Fleurs` 等 typed preset |
| subset、动态 batching、collate、morphology | `anydataset.dataset` | `OrderedIndexView`、`LoadingPlan`、`collate_fn`、`speech_collate` |
| 产生/读取 filter decisions | `anydataset.filter` | `FilterRule`、`FilterPipeline`、`DecisionView` |
| 写 store 或物化派生 view/sample | `anydataset.store` | `DatasetWriter`、`Materialized*Binding`、`inspect_store` |
| 接入模型变换 | `anydataset.provider` | provider protocol、内置 tokenizer/TTS/translation provider |
| 把 provider 放到独立进程 | `anydataset.provider_service` | server 与 remote client factory |
| 构造通用质量规则 | `anydataset.quality` | text、translation、speech rule builder |
| 固化当前可见设备与后台 producer 生命周期 | `anydataset.runtime` | `resolve_devices`、`ProducerHandle`、`ProducerStatus` |
| 超大数据集的双数据槽位轮换与固定 cost 元数据 | `anydataset.virtual_disk`（或 `anydataset.store.virtual_disk`） | `VirtualDisk`、`ActiveChunk` |

## `anydataset`

顶层模块负责“从什么物理 source 得到 canonical dataset”以及跨语言 workflow 的组装。内置
preset 默认是 map-style；自定义流式 source 和显式 `Emilia(...).streaming()` 视图使用
`IterableAnyDataset`。

```python
from anydataset import AnyDataset, Preset

dataset = AnyDataset.preset(Preset.FLEURS, split="validation")
sample = dataset[0]
```

`Spec` 只描述物理来源，`Preset` 负责 raw row 到 canonical `Sample` 的 mapping。不要在应用里读取
preset 的私有 parser 或 source cache 文件。

## `anydataset.types`

这是跨仓库的数据边界。sample key 是 `(Role, Modality)`；payload 通过 typed item accessor 读取，
不要让下游重复解析 raw mapping。

```python
from anydataset.types import Modality, Role

audio = sample[Role.DEFAULT, Modality.AUDIO]
waveform, sample_rate = audio.waveform()
seconds = audio.duration()
text = sample[Role.DEFAULT, Modality.TEXT].text()
```

结构化 codec 使用 `semantic_acoustic()` / `semantic_global()`；普通 tokenizer view 使用
`tokenizer_codes(view)`。这些 accessor 是 shape、dtype、字段集合和数值范围校验的 owner。

## `anydataset.presets`

需要数据集专属参数时直接使用 typed preset。Common Voice 的物理 preset 可以选择多个语言；
处理后资源是否按语言分仓由上层 workspace 决定。

```python
from anydataset.presets import CommonVoice, WMT19

english = CommonVoice(root="/data/common_voice", languages="en", split="train")
multilingual = CommonVoice(
    root="/data/common_voice",
    languages=("en", "zh-CN"),
    split="validated",
)
pairs = WMT19(split="train", source_lang="zh", target_lang="en")
```

`languages` 会进入 Common Voice `Spec` identity，并决定稳定的语言拼接顺序。不要使用已删除的
`language` / `langs` alias。

## `anydataset.dataset`

该模块负责逻辑 dataset view 和 DataLoader 规划，不负责业务 task batch。

```python
from anydataset.dataset import OrderedIndexView, speech_collate

subset = OrderedIndexView(dataset, [4, 1, 9])
# costs 是与 subset index 对齐的只读 CostSource，由独立 producer 发布。
loader = (
    subset.loading("cost_aware")
    .costs(costs, max_batch_memory=64_000)
    .batching(shuffle=True)
    .runtime(collate_fn=speech_collate, num_workers=4)
    .build()
)
```

`audio` / `speech` / `speech_grid` morphology 只提供通用 waveform/text/grid 契约；模型私有
`ModelBatch` 和 LightningDataModule 留在消费项目。

## `anydataset.filter`

`FilterRule.apply()` 适合一次性完整过滤；需要可续跑生产或固定/增长 reader 时先 `bind()`。

```python
from anydataset.filter import FilterRule

rule = FilterRule("nonempty", lambda: lambda sample: bool(sample), version="v1")
bound = rule.bind(dataset_factory=lambda: dataset, input_id="dataset-v1")
bound.produce(device="cpu")
accepted = bound.open()
```

未发布 decision 后缀是 unresolved，不是 reject。`RejectReplaceDataset` 只用于低拒绝率在线 CPU
安全网，不代替正式 decision cache。

## `anydataset.store`

`DatasetWriter` 写完整 canonical store；`MaterializedViewBinding`、
`MaterializedModalityBinding` 和 `MaterializedSampleBinding` 分别表达 view、modality 和整 sample
派生。`open()` 返回调用时固定 committed prefix，`open_live()` 才等待增长。

```python
from anydataset.store import DatasetWriter, inspect_store

DatasetWriter("/data/store", dataset_id="train-v1").write(samples)
info = inspect_store("/data/store")
print(info.dataset_id, info.sample_count)
```

应用不应读取 manifest、payload shard 或 staging fragment；迁移和完整性检查使用本模块公开 facade。

## `anydataset.provider` 与 `provider_service`

`provider` 定义进程内 transformation contract 和内置实现；`provider_service` 只负责进程隔离、
server 生命周期和 remote factory。先实现/组合 provider，确实需要隔离 GPU 依赖或远端执行时再加
service，不直接依赖私有 wire message。

## `anydataset.quality`

这里放跨数据集复用的 text/translation/speech 质量规则。具体项目只选择规则参数和 label，
不复制 normalization、阈值或 decision schema。

## `anydataset.runtime`

```python
from anydataset.runtime import ProducerHandle, ProducerStatus, resolve_devices

devices = resolve_devices("auto")
```

`resolve_devices()` 只把当前进程可见设备解析为稳定名称，不占卡、不启动 worker，也不加载模型。
物化 binding 与 `DecisionView` 的 `start()` 返回 `ProducerHandle`；调用方通过
`ProducerStatus` 查询进程状态，通过 `wait()`、`cancel()` 和 `close()` 管理一次
有界生产。多阶段依赖和持续 follower 仍由上层 workflow 编排。

完整稳定性清单见 [`public_api.md`](public_api.md)；dataset、materialization 和 filter 的生命周期
分别见 [`features/01_dataset_dataloader.md`](features/01_dataset_dataloader.md)、
[`features/02_materialization.md`](features/02_materialization.md) 和
[`features/03_filtering.md`](features/03_filtering.md)。
