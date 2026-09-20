# 模块二：物化——模态增加与模态 view 转换

本模块覆盖把派生结果物化成 standalone store 的两类能力：

- **模态 view 转换**：view binding 把 provider 输出的新 view（例如 LongCat /
  GLM4 token）发布成 store；sample binding 发布完整输出 sample。
- **模态增加**：modality binding 在相同 role 下补缺失模态（例如文本 → 音频 TTS）。

两类物化都支持**一边生成一边读取**，提供两种与[模块三](03_filtering.md#一边生成一边读取)
对齐的读取视图：`open()` 读取**打开时刻所有已提交 segments** 的固定前缀；
`open_live()` 返回只增不减的增长前缀。两者共享同一并发契约：读取端只看到已发布
segments，私有 fragments 对读者永不可见。

相关模块文档：

- [模块一：通用 anydataset 定义与 cost-aware dataloader](01_dataset_dataloader.md)
- [模块三：过滤](03_filtering.md)

## 概述

物化结果永远是独立可读的 canonical store。默认只保留 provider 输出；需要携带输入
view/meta 时通过 `keep_schema` 显式选择。这样训练和 filter 都只读一个 store，不存在
运行时 base/delta overlay。一对一阶段通过稳定 `sample_id` 继承 lineage，不依赖两个
dataset 的 `sample_index` 恰好一致。需要多个派生 view 时，按阶段对上一个 store 或选中
dataset 继续物化，并显式保留下一阶段所需字段。

store 的 sample/view manifest 保持 Parquet，异构或大型 payload 保持 tar shard。在线
filter 的 decision fragment 使用 Arrow IPC，但 canonical payload 不迁移到 Arrow——只有
[`../experiments/todo.md`](../experiments/todo.md) 中的代表性 benchmark 证明收益后，
才讨论新的版本化 payload 格式。

## Store 格式与写入

`DatasetWriter` 把 canonical samples 写入自描述 store，可用 `Source.STORE` 读回。

```python
import torch

from anydataset import AnyDataset
from anydataset.store import DatasetWriter, WritePermissions
from anydataset.types import (
    AudioItem,
    AudioView,
    Modality,
    Role,
)

sample = {
    (Role.DEFAULT, Modality.AUDIO): AudioItem(
        views={AudioView.WAVEFORM: (torch.zeros(1, 16000), 16000)},
    )
}

DatasetWriter(
    "/data/my_anydataset",
    dataset_id="toy-audio",
    permissions=WritePermissions(file=0o640, directory=0o750),
).write([sample])

dataset = AnyDataset.from_store(
    "/data/my_anydataset",
    views=((Role.DEFAULT, Modality.AUDIO, AudioView.WAVEFORM),),
)
restored = dataset[0]
```

- `dataset_id` 可选；省略时默认取展开后 `output_dir` 的最后一段（无名字段时是
  `"dataset"`）。
- `provenance` 记录 dataset manifest 中的语义输入状态，只接受非空字符串
  `input_id` 和 `provider_id`。`provider_id` 是全局 AnyTrain-backend +
  AnyDataset-adapter provenance，不是 sample 或 filter metadata，并参与下游
  filter-universe identity。
- `write(samples)` 与 `write(dataset_factory=...)` 互斥。默认（`num_shards=1`、
  `num_workers=0`）在调用进程内写，两种形式都接受；并行写时必须传可 pickle 的
  `dataset_factory`，让每个进程构造自己的 dataset。
- 同步写入可用 `write(..., profile=True)` 记录聚合wall spans；不改变store身份或
  持久化保证，默认关闭，暂不支持parallel profiling。见[writer profiling](../writer_profiling.md)。
- 显式 `WritePermissions(file=..., directory=...)` 是创建最终 store 及可恢复 staging、
  fragment、catalog 和 lock 时传给 syscall 的 requested mode；在线 catalog 的初始化、
  原子更新和 seal 与普通 fragment/store 文件一样，受 `umask`、default ACL 和文件系统语义
  约束；`permissions=None` 使用各操作的默认 requested
  mode。最低 owner `rw`（文件 `0o600`）和 owner `rwx`（目录 `0o700`）只校验 requested
  值；过严的 `umask` 仍可能使后续 reopen 显式失败。流程不 chmod 既有 source、parent
  directory 或其他既有路径。进程私有临时 part 使用内部权限，commit 时以公开 requested
  mode 创建最终制品。
- `max_shard_samples` 限制每个 view shard 的成员数；`max_shard_bytes` 可选限制预估
  tar 大小（含 header、padding、end blocks）。两项都适用于直接写、并行 part 写、
  可续跑 materializer、preview 和最终 repack。单个超过字节上限的 payload 保留为
  一个 oversized singleton shard，不拆分不拒绝。
- `AnyDataset.from_store(..., views=...)` 只加载选中的 view manifest 和 payload。
  该选择在 pickle/spawn 后保留，并参与 filter cache identity；物理 `Spec` 仍标识
  store 本身。

store 目录 schema 是持久的磁盘格式。`StoreDataset`、`DatasetWriter` 和 retained-file
lease 使用独立版本化的 pickle 状态作为跨 spawn/DataLoader worker 的短生命周期运行时
传输，不是持久 dataset 格式；不支持的运行时 pickle 版本显式报错。

### schema version 与迁移

reader 默认只接受 `schema_version: 3` store。v2 store 没有 provenance，是 legacy
兼容格式，只有显式 `legacy_policy="warn"` 或 `"allow"` 才能读；v2 缺失的 provenance
按空值参与 identity，不能静默猜测 input/provider 语义。发布 store 或生成 cache-sensitive
派生数据前应重新物化或迁移到 v3。

离线 `migrate_store(source, output, permissions=...)`（CLI：`anydataset-store migrate`
配合成对的 `--file-mode` / `--directory-mode`）只处理真实存在
过的上一版 canonical 布局：dataset manifest 没有 `schema_version`、sample manifest 含
稠密 `sample_index`、view manifest 用稳定 `sample_id`。迁移通过 sample manifest 的唯一
ID 映射生成 v3 view manifest，把 payload shard 复制到独立新目录，完成 v3 结构、覆盖
范围和 tar key 校验后才原子发布；源目录不修改。更早格式只能从原始 canonical dataset
重新物化。

### 完整性校验与文件 lease

发布或移动 store 前用完整性维护：

```python
from pathlib import Path
from anydataset.store import validate_store_payloads

validate_store_payloads((Path("/data/my_anydataset"),), level="full")
```

`fast` 检查 manifest 引用与 shard 存在性，`normal` 额外解析每个引用的 tar archive 并
拒绝非法/重复 member，默认 `full` 再读取引用的 payload body 并拒绝 manifest 外的额外
payload member。需要更快发布校验时可显式选 `fast` 或 `normal`。

store 默认用 PyTorch safe weights-only 反序列化读 payload，支持 tensor、基础容器和
字符串。包含自定义 Python 对象的旧 store 必须显式传
`unsafe_pickle_payloads=True`，且只应从可信来源读取。

`AudioView.FILE` 默认直接返回保留 suffix 的 `FileBytes`，不建解包 cache 也不持
lease。只有显式 `file_mode="path"` 才解包到
`$ANYDATASET_HOME/cache/store-files`，此时 reader 持有共享 lease；cache 不可写会直接
报错，不会静默退回 bytes。path mode 下需要路径跨 reader 存活时显式
`lease_store_files(...)`，再用 `cleanup_store_files(...)` 清理（存在活动 reader 时
报错）。缓存不做自动容量淘汰。

### 底层训练读取

训练时如果需要避免样本级 shuffle 频繁跨 tar shard，仍使用统一入口
`dataset.loading(...).batching(shuffle=True).runtime(...).build()`。底层
`StoreDataset` 通过私有 `_shuffle` 生成
payload-shard-local 读取计划：先按已选择 view manifest 的 shard group 排序或 shuffle，
再在 group 内 shuffle 样本；batch planner 只在同一个 group 内组 batch。`sharded_csv` 和
`tsv` 使用 Parquet row group 作为同类 index group。详见
[模块一](01_dataset_dataloader.md#ddp-分布式规划) 的 dataloader 说明。

## View 转换物化

view binding 和 modality binding 的正式发布结果都是 standalone store。
provider 只声明输出 view；materializer 用输出 view 推出输出 modality（仅模态增加路径），
并负责分片、resume、commit 和原子发布。

```python
from anydataset import AnyDataset, Source, Spec
from anydataset.store import (
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)
from anydataset.types import AudioReq, AudioView, Modality, Role

class ToyLongCat:
    output = AudioView.LONGCAT

    def __call__(self, views):
        waveform, sample_rate = views[AudioView.WAVEFORM]
        return waveform.transpose(0, 1).to(torch.int64)

def dataset_factory():
    return AnyDataset(Spec(source=Source.STORE, path="/data/my_anydataset"))


def provider_factory(device: str):
    return ToyLongCat()


output = MaterializedViewBinding(
    output_dir="/data/my_anydataset_longcat",
    access=MaterializedViewAccess.WRITE,
    dataset_factory=dataset_factory,
    provider_factory=provider_factory,
    input_id="my-audio-v1",
    provider_id="toy-longcat-v1",
    output=AudioView.LONGCAT,
    schema={(Role.DEFAULT, Modality.AUDIO): AudioReq(
        views=frozenset({AudioView.LONGCAT}),
    )},
).write(
    ViewMaterializationOptions(),
    devices="cpu",
)

dataset = AnyDataset(Spec(source=Source.STORE, path=str(output)))
```

### 选择后物化

`dataset_factory` 定义 provider 的精确输入。它返回 `SelectionView` 时，materializer
只读取选中样本、只为这些样本调用 provider，并在输出 store 中把 `sample_index` 重排为
`0..N-1`；跨阶段 lineage 继续使用继承的 `sample_id`。`selection_factory` 是独立的
reader-only 参数，只在 `open()` / `open_live()` 时投影已经物化的结果，不能用来减少
provider 工作量。

```python
decisions = translation_quality.bind(
    dataset_factory=translated_text_factory,
    input_id="translated-text-v3",
    labels="accept",
)

speech = MaterializedModalityBinding(
    output_dir="/data/translated-speech-v4",
    access=MaterializedViewAccess.WRITE,
    dataset_factory=decisions.open,
    provider_factory=tts_provider_factory,
    input_id=decisions.selection_id,
    provider_id="tts-v4",
    output=AudioView.WAVEFORM,
    schema=speech_schema,
)
```

`DecisionView.selection_id` 稳定组合 filter 的上游 `input_id`、rule identity 和 labels，
不依赖 callable `repr`。selected materialization 必须提供该类 concrete `input_id`（也可
由 `input_id_factory` 返回）；不能继续使用未筛选 universe 的 input ID。旧的 full-universe
store/resume 不会成为该 selection ID 下的合法输入，生产切换时使用新的 output 版本目录。

当输出必须携带选中的输入字段时，用现有 schema 契约声明而不是复制整个 sample：

```python
from anydataset.types import Modality, Role, TextMeta, TextReq, TextView

keep_schema = {
    (Role.DEFAULT, Modality.TEXT): TextReq(
        views=frozenset({TextView.TEXT}),
        meta=frozenset({TextMeta.LANG}),
    )
}
binding = MaterializedViewBinding(
    output_dir="/data/my_anydataset_longcat",
    access=MaterializedViewAccess.WRITE,
    dataset_factory=dataset_factory,
    provider_factory=provider_factory,
    provider_id="toy-longcat-v1",
    output=AudioView.LONGCAT,
    schema={(Role.DEFAULT, Modality.AUDIO): AudioReq(
        views=frozenset({AudioView.LONGCAT}),
    )},
    keep_schema=keep_schema,
)
```

`keep_schema` 字段必须存在于输入；与 provider 输出冲突时显式报错，不静默覆盖。
要发布多个派生 view，对上一个 standalone store 再跑一个 materializer，并显式保留下一
阶段所需字段。

### Provider 契约

`AudioTokenizerProvider` 只依赖 AnyTrain 的 `AudioTokenizer` capability，严格保留
`AudioCodeSpec.streams` 声明的原生输出，不要求 backend 暴露 decode：

- `FRAME` 的单样本值是整数 Tensor `[unit, codebook]`；
- `SEMANTIC_ACOUSTIC` 的公开类型是 `SemanticAcousticView`，值为
  `{"semantic": Tensor[time, codebook], "acoustic": Tensor[unit, codebook]}`；
- `SEMANTIC_GLOBAL` 的公开类型是 `SemanticGlobalView`，值为
  `{"semantic": Tensor[time, codebook], "global": Tensor[fixed_unit, codebook]}`。

provider 在构造时校验 stream layout 与 output view 精确一致，并在执行时校验 native
result 类型、batch、rank、codebook 轴、structured layout / `fixed_units` 和逐码本值域。
每个 id 必须是 signed integer 且满足 `0 <= id < stream.vocab_size`，越界时在写入前
显式报错。batch
provider 按真实输入 sample rate 和未 padding waveform length 分组调用 tokenizer，再
恢复原 sample 顺序；不会用 `frame_rate` 推算或裁剪 tokenizer 的实际输出长度。

`CodecProvider` 保留完整 frame codec 的历史 Tensor `[frame, codebook]` 契约，供已有
store 和确实还需要 decoder 的调用方兼容使用；它不会伪装成 AnyTrain directional
tokenizer。`GLM4Provider` 是 FRAME 方向性入口，输出 `AudioView.GLM4` 的
`[frame, 1]` raw ids。store manifest 不保存 `codebook_sizes`，因此直接读取 store 时不做
provider 级值域校验；已有 view 进入 collate 时只检查通用形状契约。

provider 可选择性实现 `call_batch(batch)` 做模型侧 batching，参数是 `collate_fn`
返回的 `SchemaBatch`。`batch_size=1` 走 per-sample `__call__`；
`batch_size>1` 要求 `call_batch`，缺失时抛 `TypeError`。单输入引用时 `call_batch` 可
返回一个输出 sequence；多输入引用时返回 `(role, modality)` 到该引用输出 sequence 的
mapping。batch provider 遇到 OOM 时，materializer 清理缓存并按原顺序递归二分 batch
重试；单样本仍 OOM 时原样抛出。

最终单样本 OOM 保留异常类型，并在异常 note 与 `materializer_singleton_oom` 日志中记录
输入 `sample_index`、可获得的 stable `sample_id`、worker、provider 阶段和 staging 位置。
不跳过样本、不写占位输出，也不自动截断或切分单样本。已经 durable 的 fragments / segments
保留；修复显存问题后以同一 binding / identity 重跑，复用已完成覆盖。尚未提交的当前批次
可能重算。模型特定的低内存或分块推理由 provider 实现；若必须丢弃样本，通过显式 filter /
selection 改变输入集合，并使用新的 selection identity 物化。

### 完整 sample 物化

`MaterializedSampleBinding` 把完整输出 sample 委托给 `SampleProvider`。当相关字段必须一起
生成和发布（而不是一次一个 view/modality）时使用。provider 直接返回 canonical sample
mapping；batch sample provider 实现 `call_batch(samples)` 并返回每个输入样本一个
canonical sample mapping。

LLM 翻译使用同一边界。`translation_request()` 为调用方选择的生成 role 绑定目标语言；
调用方注入只接收 canonical `Lang` 的 backend，`TranslationProvider` 负责配置的输入/生成
role 文本和语言校验并返回稀疏输出 sample。`TranslationBranch` 用单个 branch 的 role
pair schema 配置 sample binding；内部 materialization engine 继续拥有输入保留、`sample_id` lineage、
resume 和 commit。
Qwen 等 runtime 的模型侧语言名映射属于调用方的 backend adapter，不能进入 canonical
sample 或 AnyDataset provider identity。

多语言工作流使用顶层 `machine_translation()`。`add_source(source_id, factory)` 一次绑定
一个可重放的 map-style `AnyDataset`；当前 source 内可调用多次 `lang()`，因此同一个 WMT19
source 可以把中英两个 role 分别送给 LLM 并行翻译，无监督语料也可以直接使用
`Role.DEFAULT`。role 投影保留原 dataset 的 identity、cost 和 shuffle 契约；配置 `costs` /
`max_batch_memory` 后，provider 生产复用 cost-aware planner。每个 branch 拥有独立 producer
lock、fragment resume 和 segment catalog，并可显式分配到不同设备并行运行。

source 之间采用 append-only 状态机：当前 source 的全部 branch 完成并显式 `seal()` 后才能
`add_source()`；sealed source 不能再加语言或继续生产。这样新增 source 始终追加到 collection
尾部，既有全局 index 不移动。每个 `lang()` 可持有独立 `selection_factory`，语言特定的
`SelectionView` 只在 `open()` 时按 `sample_id` 投影；由于这里显式使用的是 reader-only
`selection_factory`，provider 仍覆盖完整 source universe。
固定 collection 读取按持久化 source/branch 顺序扁平组合，并用 `source_id:branch_id` 限定
全局 `sample_id`。完整示例和边界见
[`../machine_translation.md`](../machine_translation.md)。

## 模态增加物化

`MaterializedModalityBinding` 在相同 role 下补缺失模态。provider 声明输出 view，内部 engine
用它推出输出 modality，并在同一 role 中寻找唯一的非输出 modality 作为输入。

- 输出 modality 已存在时显式报错；该路径只补缺失模态，不负责覆盖或刷新。
- 去掉输出 modality 后同一 role 还剩多个输入 modality 时也显式报错，调用方应先用
  schema 或 transform 明确输入。
- `roles={...}` 显式限制生成角色；未设置时处理全部符合条件的 role。角色选择属于
  materializer 语义 identity，变更后不能复用旧 resume fragment。
- 生成的新 item 默认不复制 meta。label、language 等跨模态语义继承必须由调用方显式
  完成，库不替用户猜测业务规则。

provider 可以声明 `reference_role` 作为唯一例外：该 role 必须已经有输出 modality 且不会
再次生成输出；它的 view 与其他 role 的唯一输入 modality 合并后交给 provider，例如给
目标文本 TTS 提供源 role 的参考音频。reference role 不存在或缺少输出 modality 时显式
报错。

```python
from anydataset.store import (
    MaterializedModalityBinding,
    MaterializedViewAccess,
    ViewMaterializationOptions,
)
from anydataset.types import AudioReq, AudioView, Modality, Role, TextView


class ToyTTS:
    output = AudioView.WAVEFORM

    def __call__(self, views):
        text = views[TextView.TEXT]
        return synthesize(text)


def tts_provider_factory(_device: str):
    return ToyTTS()


output = MaterializedModalityBinding(
    output_dir="/data/my_anydataset_tts",
    access=MaterializedViewAccess.WRITE,
    dataset_factory=dataset_factory,
    provider_factory=tts_provider_factory,
    provider_id="toy-tts-v1",
    output=AudioView.WAVEFORM,
    schema={(Role.TARGET, Modality.AUDIO): AudioReq(
        views=frozenset({AudioView.WAVEFORM}),
    )},
    roles=frozenset({Role.TARGET}),
).write(
    ViewMaterializationOptions(),
    devices="cpu",
)
```

### Speaker 条件

`TextView.SPEAKERS` 是文本生成语音时使用的 speaker 条件 view。单条未 batch 的
`TextItem` 中它始终是一个非空 speaker id 字符串；collate 后才成为字符串序列。它不是
文本事实 metadata，也不绑定具体 TTS provider。

`SpeakerIdDataset` 通过 `(Role, Modality.TEXT) -> SpeakerAssignment` mapping 为任意
map-style canonical dataset 的一个或多个 text item 增加 speaker view，且不改变样本数量。
assignment 支持与 dataset 等长的 `aligned`、循环复用 speaker list 的 `cycle`，以及按
sample index 和显式 seed 做确定性伪随机选择的 `random`。`random` 不使用进程内 RNG 状态，
因此 DataLoader 顺序、多 worker、resume 和跨机器读取不会改变同一 index 的 speaker。
`SpeakerCartesianDataset` 只对一个显式 text reference 做 text × speakers 展开。
消费已生成的 text-major flat cells 时，`SpeechGridView(cells, speaker_ids, texts,
audio_ref)` 直接按显式 `speaker_ids × texts` 轴组装 waveform-only、speaker-first 的
`SpeechGridBatch`。`full()`、`by_speaker()`、`by_text()` 和 `cell()` 只读取所选矩形；
role 和 source index 不构成 grid 轴，也不需要额外的 grouped/block/selection 中间类型。
TTS provider 只消费已经存在的 `TextView.TEXT`、`TextView.SPEAKERS` 和可选语言 meta；
speaker 分配由调用方先组合 speaker dataset 完成。

## 执行模型

### 并行写与可续跑流水线

`write()` 支持按 part 并行物化：`num_shards` 控制写进程数，`num_workers` 控制每个写
进程内部的 DataLoader workers；并行写入时调用方应提供可 pickle 的 `dataset_factory`。
多设备 materializer 为每个设备启动一个独立 provider replica，并在 AnyDataset 私有
shard 环境中分配不同样本。每个 provider 进程只看到 `RANK=0`、`WORLD_SIZE=1`（CUDA
worker 还只看到分配给自己的单卡），不会被 vLLM 等 runtime 误判为一个跨进程分布式
实例。单模型内部的 tensor/stage parallel 仍由 provider 自己的 deploy config 管理；
它不与这里的 replica 分片混用。父进程在 setup 时固定本轮 source prefix 并把长度传给
所有 worker；`open_live()` worker 落后时先 `wait_until()` 该 watermark，领先时也只规划
这个固定 prefix，避免同一轮因 catalog 可见时序不同而产生不一致计划。

view/modality bindings 默认使用可续跑的 fragment 流水线：
库把完成的 provider batch 聚合到 checkpoint chunk 后写成 ready fragment，并按当前
universe/store 内的 dense `sample_index` 跳过已完成样本；所有样本覆盖后再原子提交最终
store 并清理 resume 目录。fragment 首次提交时执行完整 payload 校验并在 fragment 内写入
`.payload-validation.json`（当前证书 schema v3）证书；后续复用只读取证书，证书缺失、损坏或版本不支持时才
重新执行完整校验。原子发布后的 fragment 视为不可变；需要主动审计原地修改时使用显式
完整性维护入口。

- `fragment_samples` 是每个 device worker 私有 durable fragment 的样本阈值，默认
  `max(batch_size, 1024)`；多设备执行不会再按 worker 数量把该值除小。最终提交按
  `max_shard_samples` / 可选 `max_shard_bytes` 流式重新打包 tar，因此 checkpoint 粒度
  不决定发布 store 的 shard 数量。
- materializer 默认用 `shuffle=False` 保持 source-owned 顺序，适合 append-only
  segment/sample_id 依赖的流水线。需要 source-owned 随机计划的 workflow 必须显式传
  `shuffle=True`（并固定 `seed`）；输出仍按原 sample index 提交，resume coverage
  也不因顺序变化。顶层 `machine_translation()` 默认已为正式翻译流程显式启用
  `shuffle=True`，其他 workflow 不会被隐式改序。
- 调用方可通过 `max_new_samples` 或显式递增的 `sample_indexes` 配合 `finalize=False`
  只完成本轮计划范围并保留同一输入 identity 下的 resume fragment；最终一次调用用默认
  `finalize=True` 只补齐缺失 index，覆盖完整输入后原子发布。限定范围不允许同时
  finalize。
- resume metadata 与本次运行不兼容时，旧目录会先原子重命名为相邻的
  `.<output>.resume.stale-*` 目录，避免在共享文件系统上同步递归删除大量 fragment
  阻塞新任务。
- materialization binding 的 requested `permissions` 会写入 resume metadata；续跑必须传
  相同值（包括 `None`），不一致会在复用 fragment 前显式报错。metadata 不记录或校验
  `umask` 与 effective mode；需要 effective mode 一致时，调用方应在各次运行中保持 launcher
  的 `umask` 稳定。策略覆盖 anydataset 持有的 staging、fragment、lock 和最终 store，不覆盖
  进程私有 part、provider 在返回 payload 前自行创建的文件或 runtime logs。
- 未提供显式 semantic ID 时，自动 factory 标识会纳入函数代码、默认参数、closure 值和
  callable 实例状态（Tensor 按真实内容生成固定长度摘要）。提供 `input_id` 或
  `provider_id` 后，对应 ID 成为权威 identity marker，execution-only factory state 可
  以变化而不破坏续跑。输入 universe、模型 checkpoint、adapter 或其他输出语义变化时
  必须更新 ID。
- `write_workers` 控制每个 materializer worker 内的后台写线程数（默认 1），让 provider
  计算和 fragment 落盘重叠；`write_prefetch` 控制待写任务上限。
- 每个 materializer rank 的 writer 完成 fragment 后，会在 rank 进程内把确定性分配给
  自己的 fragment 归并成一个 rank part。主进程最终只归并这些 part，并负责全局索引覆盖
  校验、统一 manifest 和原子 ready 标记。
- `device="auto"` 尊重父进程的 `CUDA_VISIBLE_DEVICES`；未设置时使用 PyTorch 可见的全部
  CUDA 设备。多卡时每张卡启动一个 spawn worker，每个 worker 只继承分配给自己的物理卡，
  并在进程内统一以 `cuda:0` 加载 provider。

### 一次性预览

`preview()` 提供一次性预览物化：

```python
preview = materializer.preview(
    "/data/my_anydataset_audio-50k",
    dataset_factory=dataset_factory,
    provider_factory=provider_factory,
)
```

preview 从 resume fragment 发布独立 canonical store，校验 dataset/provider identity，
但不修改 resume 状态。

### Provider server 进程隔离

重模型 provider 或 filter predicate 可以通过 `ProviderServer`、
`RemoteProviderFactory` 和 `RemoteFilterFactory` 常驻独立进程。server 进程只拥有
provider 和设备状态；materializer 进程只读 dataset、组 batch、通过 proxy provider
请求 server，并继续负责 fragment、resume 和 commit。需要隔离 CUDA 与数据读取 worker
时，`Runtime(server_start_method="spawn")` 让调用方把 device 当作路由键，不在写入或
过滤进程里设置 torch device。详见 [`../provider_service.md`](../provider_service.md)。

### 性能参数

公开物化入口默认使用 `num_workers=2`、`prefetch_factor=4`；dataset factory 必须满足
reader start method 的进程传递约束，不满足时显式使用 `num_workers=0`。高吞吐任务仍应
在调用方 workflow/job wrapper 中显式设置
`batch_size`、`num_workers`、`prefetch_factor`、`write_workers`、`write_prefetch`、
`fragment_samples`、`max_shard_samples`、`max_shard_bytes` 和 `devices`。性能边界与基准
见 [`../performance.md`](../performance.md)。

## 一边生成一边读取

物化的在线模式是生产/消费分离的入口，与[模块三](03_filtering.md#一边生成一边读取)使用
**同一套读取视图契约**。物化和过滤在“生成-读取”上的 API 对齐设计如下。

### 两种读取视图（物化/过滤对齐）

所有“边生成边读”能力提供两个一等公民读取视图，共享同一并发契约：
**读取端只能看到已发布的 segments，私有 fragments 对读者永不可见**。

| 读取视图 | 语义 | 物化侧 | 过滤侧 | 适用 |
| --- | --- | --- | --- | --- |
| **固定视图** | 打开时刻固定前缀，长度不变；重开/重载见新提交 | READ binding `.open()` | `DecisionView.open()` | 标准训练（epoch 边界刷新）、需要稳定长度的场景 |
| **增长视图** | 显式 refresh 后观察新提交，长度只增不减 | READ binding `.open_live()` | `DecisionView.open_live()` | 持续消费：增量训练、在线评估、监控 |

```text
                物化 binding                 过滤 DecisionView
生产            produce() / start()           produce() / start()
固定读取        open()                        open()
增长读取        open_live()                   open_live()
状态            status()                      status()
标签选择        —                             select()
```

生产侧两侧对称：`produce()` 是同步生产入口，`start()` 是同一有界调用的后台入口；
两者都只追加不可变提交段。读取侧 `open()` 固定前缀，
`open_live()` 观察增长；`open()`/`open_live()` 都绝不构造 provider、绝不获得 producer
lease。**方法名语义全局统一**：`open()` 表示固定视图、`open_live()` 表示增长视图，不因类
而异（见[模块三](03_filtering.md#一边生成一边读取)）。

复用这些入口时，`MaterializedViewBinding` 要求顶层显式声明
`access=MaterializedViewAccess.READ` 或 `WRITE`。READ binding 不配置 provider，允许
`open()` / `open_live()` / `status()`；WRITE binding 必须配置 provider，允许
`produce()` / `start()` / `status()`。访问权限与固定/增长可见性正交，错误角色在入口直接抛出。
READ 入口直接检查已发布状态，不创建 access lock 或父目录，因此可从只读文件系统消费；
WRITE lease 对其他 WRITE 排他，但不阻塞 `open_live()` 与 producer 并行。实际 producer
唯一性仍由 `<root>/.producer.lock` 保证。

### 增长视图语义

`open_live()` 在打开时取得已发布快照，之后由 `refresh()` 安装新提交的前缀。
刷新不等待未来数据；payload、index、metadata 使用同一个 catalog 的发布边界。

- `__len__`、segment 信息、identity、metadata 和正负索引都读取当前快照，不隐式刷新。
- 标量、批量和 identity 访问越界立即抛出 `IndexError`。
- `refresh()` 返回 `DatasetGrowth` 或 `None`；即使长度不变，也会更新 sealed 状态。
- `wait_until(count, timeout=None)` 显式刷新并等待至少 `count` 个样本已发布；
  sealed 后无法满足请求则抛出 `IndexError`，等待超时则抛出 `TimeoutError`。
- pickle/spawn 保留已有快照，worker 显式刷新后才可见增长。
- `close()` 释放有界 segment store pool 中已打开的 readers；不等待 producer。

`status()` 报告已发布 coverage、`sealed` 和 `writer_active`。状态查询不获取 WRITE
lease，只以非阻塞方式探测实际内核锁；不创建锁文件或目录。锁文件存在不代表 writer
在运行，未完成且没有 writer 表示当前空闲、可以恢复。该观测会随并发活动改变，不能
替代 `ProducerHandle` 的进程退出结果。物化和过滤各自独立 `start()`，没有统一调度器。

与固定视图一样，`open_live()` 校验 catalog 的 `dataset_id`、`split`、provenance 和 schema
identity，读取端永不看到未 commit 的私有 fragment。

`open_live(selection_factory=...)` 可把固定或动态 selection 投影到增长中的物化
universe，返回非阻塞动态读取视图。该参数只影响 reader，不裁剪 provider 的生产
输入；一对一动态投影要求源与目标保持 append-only `sample_id` 顺序。多个过滤阶段可因此
在最终读取边界链式求交，详见[跨物化阶段的动态链式过滤](03_filtering.md#跨物化阶段的动态链式过滤)。

### 生产方与读取方隔离

WRITE binding 的 `produce()`/`start()`/`write()` 是生产入口；READ binding 的
`open()`/`open_live()` 是只读消费入口。
物理输出 root 是两者的协调地址。配置相同 root 和兼容逻辑 identity 的入口观察到同一
已提交对象；它们不通过 provider 实例、进程本地状态、设备策略或调用方可见的 update
check 协调。

**生产方与读取方是两个独立角色，通过已提交前缀协调，互不了解对方**：

| | 生产方 | 读取方 |
| --- | --- | --- |
| 入口 | `produce()` / `start()` | `open()` / `open_live()` |
| 需要的参数 | `device`、`provider_factory`、`max_new_samples`；写入侧 `batch_size`、`num_workers`、`write_workers`、`fragment_samples` 等 | **无**（只轮询已提交 catalog，不持有 GPU、模型或批量配置） |
| 典型运行环境 | 独立 producer job / 后台进程 | 训练进程 / 评估进程 |

读取入口 `open()`/`open_live()` 绝不构造 provider、绝不获得 producer lease，也不接受
device 或批量参数——这正是隔离的意义：读取进程不持有模型和设备状态，生产配置变化
不影响读取。生产参数在每次 `produce()` 或 `start()` 调用显式传入
（或由生产 job 脚本固定），生产
循环由生产方显式控制（可以每轮只发布一个窗口、按预算停止）；`start()` 返回
`ProducerHandle`，支持 `status()`、`wait(timeout=...)`、`cancel()` 和 `close()`，
但不自动编排多个业务阶段。`costs` 只接受与物化输入 index 对齐的只读
`CostSource`；callback、CostSpec、序列和 iterable 均拒绝，cost 由独立 producer 发布。
启用 `costs` / `max_batch_memory` 时，可用 `cost_name` 给这个不透明
planner 单位命名，并通过 `CostBatching` 配置 aggregation、planning window、padding bound
和最老样本策略；materializer 仍拥有 sampler、collate、distributed tail 和 index resume
不变量。物化报告会记录实际 plan 的成本、配置和预算利用率，但不会把任务特有的
tokenizer 或成本规则写进 AnyDataset。调用方还可以用 `work_metrics` 声明输出 sample 的
命名工作量；AnyDataset 统一汇总单位总量及 provider/wall throughput，指标提取规则仍由
provider 或 workspace 持有。

`CostBatching(drop_oversized=True)` 的告警并丢弃模式只用于接受稀疏输出的普通
DataLoader。materializer 必须为每个输入 index 提交一个输出 sample，因此要求
`drop_oversized=False`（默认的严格模式）；超预算样本应通过增大 budget 或在进入
materializer 前显式筛选。

```python
from anydataset.dataset import CostBatching
from anydataset.store import (
    MaterializedViewAccess,
    MaterializedViewBinding,
    ViewMaterializationOptions,
)

write_binding = MaterializedViewBinding(
    output_dir=store_root,
    access=MaterializedViewAccess.WRITE,
    dataset_factory=source_factory,
    provider_factory=provider_factory,
    dataset_id=logical_dataset_id,
    staging_dir=staging_dir,
    input_id=input_id,
    provider_id=provider_id,
    keep_schema=keep_schema,
    output=AudioView.LONGCAT,
    schema=output_schema,
)

# 专职生产者 job：有界调用，最多计算 max_new_samples 行。
write_binding.produce(
    ViewMaterializationOptions(
        costs=costs,
        max_batch_memory=64_000,
        cost_batching=CostBatching(ordered=True),
    ),
    device="cuda:0",
    max_new_samples=50_000,
)

# 消费进程：每个 epoch 边界重开一次。
read_binding = MaterializedViewBinding(
    output_dir=store_root,
    access=MaterializedViewAccess.READ,
    dataset_factory=source_factory,
    dataset_id=logical_dataset_id,
    input_id=input_id,
    provider_id=provider_id,
    output=AudioView.LONGCAT,
    schema=output_schema,
)
with read_binding.open() as dataset:
    train_one_epoch(dataset)
```

### 逻辑模型

`catalog.json` 是原子 append-only manifest。每个 entry 命名 `segments/` 下的一个不可变
canonical store 并记录其全局 `[start, stop)` 范围。每个 segment 只含该 delta，使用
局部 dense index `0..stop-start-1`；消费者把所有 catalog entries 拼接成逻辑 dataset
`0..latest`。root 或 catalog 缺失是合法的空前缀，打开它不创建目录、catalog、provider、
writer 或 lock。

固定和增长 reader 都只根据 catalog 建立 lazy segment 路由；打开 catalog 不等于打开每个
delta store。实际访问某个 segment 时才校验并打开其 canonical store，reader 通过内部 LRU
同时保留至多 8 个 store，淘汰时关闭 manifest、payload 和 retained-file lease。因此文件
句柄和已提交 segment 总数无关；一个包含数万个 segment 的 catalog 不会在线性占用 FD。
catalog identity 在打开时校验，具体 delta store 的 manifest、provenance、sample count 和
views 在该 segment 首次访问时显式校验。

segment layout 使用 catalog schema version 2；version 1 catalog 显式拒绝并要求重新生成，
不通过路径别名或类型别名静默读取。

```text
physical root
├── catalog.json
└── segments/
    ├── 00000000-000000000000-000000050000/  # [0, 50k)
    ├── 00000001-000000050000-000000100000/  # [50k, 100k)
    └── 00000002-000000100000-000000127381/  # [100k, 127381)

consumer opened after revision 1 -> fixed logical dataset [0, 100k)
consumer opened after revision 2 -> fixed logical dataset [0, 127381)
```

### 不可见性与一致性

- 每个 `produce()` 调用持有 `<root>/.producer.lock`，同一 root 的第二个 producer 被拒绝。
- provider 输出先进入私有可续跑 fragment；`fragment_samples` 只控制 fragment 写盘粒度。
  每个 fragment durable 后立即上报；producer 计算所有已上报 fragment 覆盖的最长稠密
  前缀，把新增范围发布为不可变 segment，并原子推进 catalog watermark。乱序完成但位于
  空洞之后的样本继续保持私有，直到空洞补齐。
- 每次调用最多计算 `max_new_samples` 个缺失行，而每次 catalog 发布立即对增长 reader
  可见。失败调用留下的内存尾部尚未 durable；已经 durable 但位于空洞之后的 fragment
  保持私有，下一次调用复用并补齐空洞。
- catalog 写入原子，消费者看到的是上一个完整 catalog 或下一个完整 entry，绝无部分
  entry。
- 失败的 provider run 只留下未 commit 的私有 fragment。兼容 identity 的后续 run 复用
  durable coverage 只计算缺失 index；输入可以单调增长追加后缀，缩小输入或改变 identity
  被拒绝。
- source 暴露 `sealed=True` 且完整覆盖已 commit 时 catalog sealed；没有 `sealed` 属性的
  普通 map-style source 在完整 commit 后同样按 fixed+sealed 处理；只有显式
  `sealed=False` 的 source 才保持可追加。
- 固定视图 `open()` 固定选中的 catalog revision，之后追加的 revision 对已打开 dataset
  不可见，DDP loader setup 使用本地固定长度且不发起 collective；增长视图 `open_live()`
  在显式 refresh 或 wait_until 时观察新 revision，DDP loader setup 由 rank 0
  广播 setup 时捕获的 committed prefix，所有 rank 使用同一轮 plan。两个入口都从不接受
  provider 或 device；`status()` 只检查已提交前缀，从不构造 provider。

### Identity

一个物化由以下项标识：`dataset_id`、`split`、`input_id`、`provider_id`、输出 view 与
schema contract。每个 catalog entry 和 delta store 必须匹配该 identity；用不同 identity
复用物理 root 是硬错误。物理路径、device、batch size、进程拓扑、cache 位置、service
endpoint、segment size 和 writer 并发是执行细节，不进入语义 identity。未提供显式
semantic ID 时，resume 兼容性对相应 factory 做 fingerprint；提供 ID 后该 ID 是权威，
调用方必须在 source 或 provider 语义变化时更新。

READ binding 可以显式设置 `identity_ignore_keys=frozenset({...})`，用于已经由调用方证明
lineage 等价、但历史 catalog 中个别 identity 字段名称不同的只读兼容。允许的 key 是
`dataset_id`、`split`、`input_id` 和 `provider_id`；未列出的差异仍逐字段报出
expected/observed。`output_id` 是输出 view 与 schema contract 的唯一持久化摘要，始终严格且
不能忽略。校验通过后，dataset、universe identity 和 decision cache key 继续使用磁盘
catalog 的真实完整 identity，而不是删除字段后重新计算 hash。磁盘 identity 尚不可见时，
兼容 reader 不提前构造 hash。WRITE binding 不接受该参数；生产侧必须使用完全一致的
identity 或先完成显式迁移。

`sample_id` 是稳定的跨阶段 lineage key；`sample_index` 只是 universe 内或单个物理
delta store 内的 dense ordinal。每次 commit 在每个 segment 本地重新编号，同时保留每个
source `sample_id`。输入是 `SelectionView` 时，其有序 `sample_id` lineage 只在消费者
边界投影到已提交输出前缀；未物化的 source suffix 合法，未知/重复 lineage 或不在
source universe 的 selection row 是错误。

### 失败契约

- 缺失 catalog 是空前缀，不是请求生成数据。
- 无法识别的非空 root 是错误；catalog 缺口、重叠、重写、路径逃逸或损坏 delta store
  是错误。
- store/input/provider/output-contract identity 不匹配是错误。
- provider 启动或执行失败只由 producer 返回。
- 部分 fragment 永不暴露给消费者。
- producer lease 对每个物理 root 独占。
- selection 投影必须保持一对一 `sample_id` lineage。

### 验证清单

- 打开未初始化 root 返回长度 0 且不写任何东西。
- 打开同一兼容 root 返回其 catalog 命名的前缀。
- 固定视图：在后续 commit 前打开的 dataset 保持原长度；下一个 epoch 重开观察到最新前缀。
- 增长视图：producer 提交后，旧快照保持稳定；refresh 后才观察到增长。
- 增长视图：越界立即报错；显式 wait_until 刷新并等待，超时或 sealed 后按契约报错。
- 每个 committed segment 是不可变 delta，逻辑 dataset 是从 index 0 到最新 segment 的
  拼接。
- provider 失败不能暴露未 commit 的 fragment。
- 每个 durable fragment 完成后立即发布新增的稠密前缀；重复调用从 committed watermark
  继续。
- producer 重跑复用 durable fragments 并支持 append-only 输入增长。
- 第二个 producer 和任何 identity 不匹配显式失败。

## 相关文档

- [模块一：通用 anydataset 定义与 cost-aware dataloader](01_dataset_dataloader.md)
- [模块三：过滤](03_filtering.md)
- [Provider 进程服务](../provider_service.md)——远程 provider/filter 执行。
- [性能说明](../performance.md)——fragment/repack、manifest 合并、写线程的性能边界。
- [公共 API 边界](../public_api.md)——materializer/provider 的稳定导入路径。
