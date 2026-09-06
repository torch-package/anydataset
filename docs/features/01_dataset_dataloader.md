# 模块一：通用 anydataset 定义与 cost-aware dataloader

本模块覆盖 `anydataset` 的基础数据模型：物理来源（`Spec`/`Source`）、canonical
`Sample` 结构、字段选择（`Schema`/`View`/`Meta`）、universe/selection 语义，以及
cost-aware 动态 batch 的 dataloader（planner、DDP 同步、callable cost、locality）。

相关模块文档：

- [模块二：物化](02_materialization.md)——模态增加与模态 view 转换的物化
- [模块三：过滤](03_filtering.md)——过滤规则、decision cache 与在线替换

## 核心目标

把物理数据来源、数据集字段映射和训练时字段选择分开。数据集读取阶段尽量保留事实，
训练阶段再由用户用 schema 明确声明需求。

```python
Sample = Mapping[tuple[Role, Modality], AudioItem | ImageItem | TextItem]
```

- `Spec` 只描述物理数据源：source、path、split、version 和 load options。
- `Source` 只负责 prepare 和 raw row iteration，不猜测任务、字段名或语义。
- `Preset` 把内置数据集映射到 `Spec`，并用 `parse_fn` 把 raw row 转成 canonical `Sample`。
- `Schema` 使用 `(Role, Modality) -> Requirement` 表达一次训练或读取真正需要的 view 和 meta。
- `collate_fn(schema)` 只按照 schema 整理 batch，不为缺失字段补隐式默认值。

## 类型心智模型

`Role` 描述 item 在样本里的位置，例如 `DEFAULT`、`SOURCE`、`TARGET`。同一个样本里
有多份同模态数据时用 role 区分，而不是发明新的字段名。

`Modality` 描述数据类型，例如 `AUDIO`、`TEXT`、`IMAGE`。它决定 item 的类型和可用
view/meta 枚举。

`View` 描述同一份数据的表示方式，例如音频的 waveform、file、LongCat codes、DAC codes
或 speaker-axis metadata。新的编码或派生结果应优先作为 view，而不是改写原始 item。
每个 view 必须有稳定且唯一的值类型；例如 `AudioView.WAVEFORM` 始终是
`(waveform_tensor, sample_rate)`，不能在 grouped 数据集中临时变成
`{speaker_id: waveform}` 这类 mapping。需要表达 speaker 轴顺序时使用独立 view，
例如 `AudioView.SPEAKERS`。

`Meta` 描述旁信息，例如 label、labels、language。meta 必须在 schema 中显式声明后才会
进入 batch。

核心 API 不内置任务枚举。即使是图像分类、基础 audio codec 或机器翻译文本对这类常见
布局，也应通过显式 schema helper 表达；组合型、研究型或仍在快速变化的任务尤其不应由
底层猜测。

## DatasetUniverse、Operation 和 Selection

`DatasetUniverse` 表示某个流水线阶段完整、稳定的 map-style sample space。filter
decision 始终覆盖绑定阶段的完整 universe；`SelectionView` 保存 membership decision，
并在读取边界按 universe 顺序求交集。materializer 则把 `dataset_factory()` 返回的对象
作为精确输入：返回 `SelectionView` 就只物化选中样本，并为输出建立新的稠密 universe。

```text
SelectionView(U0, S0)
  -> materialize selected samples with input_id=filter selection identity
  -> dense U1, preserving selected sample_id values
  -> filter every sample in U1
  -> SelectionView(U1, S1)
```

因此链式 `filter -> synthesize -> filter -> tokenize` 中，filter 覆盖各自绑定的完整
universe，而 synthesize/tokenize 只覆盖其 `dataset_factory` 实际返回的输入。把上一阶段
`DecisionView.open()` 直接作为下一物化阶段的 factory，就不会为 reject 样本调用 provider。
`selection_factory` 是另一条只读投影入口，不裁剪 provider。未完成判定是 unknown，不等于
reject。正索引只等待解析该返回位置所需的判定；`len()`、负索引、完整 index 列表和
shuffle plan 需要完整 selection，因此等待全量判定完成。

`sample_id` 是一对一变换之间唯一稳定的 lineage key。transform writer 必须继承它，
selection 跨阶段 rebase 也按它对齐；缺失或重复 ID 直接报错。`sample_index` 只是在一个
universe/store 内的 `0..N-1` dense ordinal，用于本地覆盖、manifest lookup 和物理顺序，
不证明跨阶段对齐。

filter decision identity 不包含返回 labels，因此同一规则的 decisions 可以重新选择。
selected materialization identity 必须包含上游 input、filter rule 和 labels；使用
`DecisionView.selection_id` 作为下游 materializer 的 `input_id`，不要复用未筛选输入 ID。

### 显式 ordered index view

`IndexSelection` 表达绑定到 `DatasetUniverse` 的 membership，并按 universe 顺序返回
选中项。需要读取 split manifest 等外部给定顺序时使用 `OrderedIndexView`：index 可以
任意排序，但必须唯一且位于 dataset 范围内。它会转发 lightweight `cost_row()` 和
`global_index()`；底层是 `MapStyleABC` 时，dataloader shuffle 继续使用底层 index group
的 locality，并在完整 index view 上完成无重复、无遗漏的 DDP rank 分配。

## Preset 和 Schema

Preset 应该尽量保留数据集天然提供的信息。例如语音到语音翻译数据集可以同时产出 source
audio、target audio、source text 和 target text。是否把这些字段用于训练，由用户 schema
决定。

当前内置 preset 是 `MNIST`、`CIFAR10`、`FLEURS`、`LIBRISPEECH_ASR`、
`LIBRITTS`、`COMMON_VOICE`、`COVOST2`、`CVSS_T`、`EMILIA`、`ESC50`、`NSYNTH`、`FSD50K`、
`UNIST` 和 `WMT19`，全部为 map-style，通过 `AnyDataset.preset()` 创建。新增 preset 时只把物理
`Spec` 和 raw row 到 canonical `Sample` 的映射放进 preset；过滤、模型编码、训练采样
权重等业务规则留在调用方或更高层模块。Hugging Face `streaming=True` 被显式拒绝。

数据集专属参数使用 typed preset 类：`CommonVoice` 只接收 `languages`，`Fleurs` 使用
`locale`，`WMT19` 使用 `source_lang` / `target_lang`，其 `config_name` 由 preset 保留并
内部派生。调用方不通过任意 loader options 绕过这些契约。

字符串 shorthand 由 `resolve_spec` 解析：

```python
from anydataset import resolve_spec

spec = resolve_spec("mnist:train")
hf = resolve_spec("hf://ylecun/mnist:train")
disk = resolve_spec("hf-disk:///data/mnist_saved:validation")
files = resolve_spec("hf-files://org/files:train")
store = resolve_spec("store:///data/my_anydataset:train")
tsv = resolve_spec("tsv:///data/common_voice/en:train")
csv = resolve_spec("sharded_csv:///data/bitext:train")
```

## Source 注册

`Source` 枚举表达核心内置物理来源类别：`HF`、`HF_DISK`、`HF_FILES` 和 `STORE`。
source 注册器还可以挂载字符串 key；当前内置字符串 key 有 `tsv` 和 `sharded_csv`。

- `hf-files` 面向 Hugging Face Hub 上的文件树，列举并下载 repo 文件，raw row 只包含
  repo、revision、相对路径和本地缓存路径等物理信息。它不解码音频、不生成 canonical
  字段，也不内置具体数据集规则；例如 `FSD50K` preset 通过
  `path_template="clips/{split}"` 和 `suffixes=(".wav",)` 使用它，再在 preset parser
  中加载 waveform。
- `tsv` 面向本地表格调试和 Common Voice 本地包，读取文件路径、
  `<path>/<split>.tsv`，或按 `subdirs` load option 的顺序读取各子目录下的同名 split。
  TSV 保持为可读的事实来源；source prepare 与 `sharded_csv` 共用 delimited→Parquet
  缓存逻辑，在物理 `Spec` cache 下按文件生成 Parquet part，读取侧通过 row group 提供
  map-style 随机访问，并声明 `ShardingSource`。`root_field` 在读取时注入，不写入
  Parquet 列。`prepare_workers` 语义与 `sharded_csv` 相同，且不进入 `Spec.id`。
  Common Voice 默认只选择最新 `cv-corpus-*`，语言目录来自该 corpus；如果旧 corpus
  有最新 corpus 缺失的语言，preset 显式报错。
- `sharded_csv` 面向已经物理分片的 CSV 目录，读取 `shard_<index>/<number>.csv`
  数字文件名，设置 split 时读取 `<path>/<split>/shard_<index>/<number>.csv`。
  非数字 CSV 文件名会被忽略并写 warning。CSV 保持为可读的事实来源；source prepare
  默认在物理 `Spec` cache 下按文件并行生成 Parquet part，最后原子提交 manifest。
  未变化的 part 会复用，变化的 CSV 只重建对应 part。并发 prepare 只允许一个进程构建，
  其他进程等待已提交 manifest；构建进程退出时由下一个进程接管，超时则显式报错。
  `load_options.prepare_workers=0/1` 可显式禁用 process pool。

新物理 source 类型可以用小工厂注册。`anydataset.dataset.source` 的公共面只包含
`DatasetSource`、`DirectDatasetSource`、`ShardingSource` 和 `register_source`；内置 source 实现保持私有：

```python
from pathlib import Path
from anydataset import IterableAnyDataset, Spec
from anydataset.dataset.source import DatasetSource, register_source

class DatabaseSource(DatasetSource):
    def prepare(self, spec: Spec, cache_path: Path):
        return connect_rows(spec.path, **spec.load_options)

register_source("database", DatabaseSource)

dataset = IterableAnyDataset(
    Spec(source="database", path="postgresql://host/db", split="train"),
    parse_fn=parse,
)
```

如果 source 只打开已存在资源、不需要 AnyDataset prepare state，则实现
`DirectDatasetSource.open(spec)`；入口不会为它创建
`$ANYDATASET_HOME/cache/sources/...`。需要转换、下载清单或 prepare lock 的 source 继续实现
`DatasetSource.prepare(spec, cache_path)`。

`register_source` 的 `operational_load_options=(...)` 声明不改变 prepared 物理数据的
source-specific option，它们被排除在 `Spec.id` 之外；`prepare_workers` 对所有 source
都已按 operational 处理。注册自定义 source 要在构造任何使用该 key 的 `Spec` 之前完成，
确保 identity policy 在使用前固定。

### 全局分片契约

需要为 iterable scan 提供高效全局分片时，source 可以实现
`ShardingSource.iter_shard(dataset, *, num_shards, shard_id)`。输出必须是精确的全局
modulo shard：每项是 `(sample_index, raw_row)`，`sample_index` 从 `shard_id` 开始并按
`num_shards` 稠密递增。入口会拒绝非二元 tuple、bool/非整数索引和已产出序列中的缺口、
重复或错 shard 索引。单个未知长度 iterable shard 无法独立证明末尾完整覆盖或 row/index
对应关系，这两项仍由 source 契约负责。

`hf-disk`、`store`、`tsv` 和 `sharded_csv` 的 prepared dataset 支持按全局下标随机读取。
Hugging Face `streaming=True` 在 `Source.HF` 入口显式拒绝；需要可索引本地数据时使用
`Source.HF_DISK`。dataset 层的 `iter_shard()` 是唯一的全局 modulo shard 语义，产出
`(sample_index, sample)`；`IterableAnyDataset` 默认要求 source-native 分片，不会
机会主义地调用 raw dataset 的 `shard()` 或扫描完整流。兼容旧 source 时必须显式传入
`allow_scan_fallback=True`。

### 缓存与 identity

缓存根目录统一由 `ANYDATASET_HOME` 控制（未设置时为 `~/.cache/anydataset`）。
物理 source prepare cache 写在 `$ANYDATASET_HOME/cache/sources/<spec_id>`，只由 `Spec`
决定。每个物理 `Spec` 字段都参与 `Spec.id`：source、path、split、version 和物理
`load_options`；operational option 被排除。

`AnyDataset(...)`、`AnyDataset.preset(...)` 和 `AnyDataset.from_store(...)` 可显式传
`cache_permissions=WritePermissions(file=0o640, directory=0o750)`。该关键字不进入 preset
的 `load_options` 或 `Spec.id`，控制 anydataset 自建的 source metadata/lock、转换后的
tabular Parquet，并显式启用 store validation marker。canonical store 默认读取只使用
进程内 validation cache，`AudioView.FILE` 默认返回 `FileBytes`，两者都不创建持久文件。
只有显式 `file_mode="path"` 才创建解包 cache 和 lease/lock。
Store manifest 的 sample/view row-group 读取缓存默认各保留 2 个 group；访问 index 明显
打散时可按内存预算显式调大 `AnyDataset.from_store(...,
max_cached_groups=N)`（底层 `read_store_dataset` 也接受该参数）。它是进程内运行时选项，
不进入 `Spec.id`，也不改变物理 manifest。
显式值是创建 syscall 的 requested mode，effective mode 仍受进程 `umask`、default ACL
和文件系统语义约束；`None` 使用各操作的默认 requested mode。流程不会仅因选择该策略而
chmod 既有路径。

Hugging Face `Source.HF` 将 `datasets.load_dataset(cache_dir=...)` 绑定到当前
`$ANYDATASET_HOME/cache/sources/<spec_id>`，因此完整 source cache、prepare metadata 和
锁都由同一个物理 `Spec` 目录复用。`HF_DATASETS_CACHE` 仍保留给直接调用 Hugging Face
的代码；`Source.HF_FILES` 的 Hub 下载仍遵循 `HF_HUB_CACHE`，其次是 `HF_HOME/hub`。
AnyDataset 不会把不同 `Spec` 的 source 下载混入全局 datasets cache。

## Cost-aware dataloader

Map-style `AnyDataset` 可以从轻量 index-level cost 规划动态 batch，不需要解析完整训练
样本。cost 有四种来源：

- `None`：单位 cost，固定大小 batch。
- 稳定整数 iterable：与全局 dataset index 对齐，惰性读取。
- callable：把 `parse_fn` 使用的轻量 row 映射成整数 cost；这是同步 planner 兼容路径，
  loader 构建时会发出 `RuntimeWarning`（标量 int 不接受，因为常量 cost 不携带额外信息）。
- `ManifestCostSource`：按稳定 sample ID 把昂贵 callable cost 持久化为可随机访问的
  manifest；planner 只消费已发布值，显式启动的 rank-local `CostProducer` 在独立运行时
  连续计算整个 local shard。producer 不以当前 epoch 的 sampler 子集为 scope，也不因请求队列
  暂时为空而停止；已发布的 cost 可在 identity 不变时跨 epoch、loader 和训练运行复用。

cost 的 identity 至少包含 dataset revision、稳定 sample identity、cost 函数/row schema
版本、会影响结果的 tokenizer/codec/model/runtime 版本，以及 `rank_id`、`world_size` 和
`sharding_version`。这里的 cost 语义是 rank-local：即使两个 rank 的样本 cost 数值相同，也
不能省略 rank scope 后跨 shard 复用。epoch 和 shuffle seed 不是 cost identity 的一部分，前提
是 cost 函数本身不依赖它们。

```python
dataset = AnyDataset(spec, parse_fn=parse)
dataloader = (
    dataset.loading("cost_aware")
    .costs(
        lambda row: row["frames"],
        max_batch_memory=64_000,
    )
    .batching(
        cost_aggregation="padded_max",
        planning_window=256,
        distributed_plan_sync="epoch",
        shuffle=True,
    )
    .runtime(collate_fn=collate, num_workers=4)
    .build()
)
```

对 store-backed dataset，callable cost 收到的是 manifest row 而不是物化后的 payload
sample，因此可以在不加载音频 tensor 的情况下读取长度元数据。

物化内部可通过 `.batching(plan_observer=...)` 给同一 planner 传入观测函数；它只在 plan
真正交给 DataLoader 时接收 index、sample costs、按当前 aggregation 计算的 batch cost 和
budget。该 hook 用于通用 worker telemetry，不把成本名称或领域含义硬编码到 dataloader。

### LoadingPlan 构建器

可复用的训练配置用不可变 loading plan 构建。`sequential` 使用单位 cost，
`cost_aware` 暴露通用动态 planner，`locality_aware` 要求显式 cost 并把 cost 重排限制在
source-local window 内：

```python
plan = (
    dataset.loading(preset="locality_aware")
    .costs(lambda row: row["frames"], max_batch_memory=64_000)
    .batching(shuffle=True)
    .runtime(collate_fn=collate, num_workers=4)
)

config = plan.effective_config()
dataloader = plan.build()
```

`locality_aware` 当前使用 2,048-sample planning 和 locality windows；这些窗口只限制 planner
的内存、排序和请求粒度，不限制 producer 的进度。显式启动的 producer 会独立向前扫描完整
rank-local shard；调用方需要接受首步 cost 等待和完整 rank-local plan 的生成延迟。多卡时该
preset 默认使用 `distributed_plan_sync="epoch"`，在首个 batch 前完成 mode agreement、plan
count/tail 对齐和 preflight collectives，之后不再进入 planner collective；这些同步不会改变
producer 的 whole-shard scope。需要复用跨任务 cost 时，同一 rank 的多个 loader 应共享
相同 identity 的 `CostManifest` / `CostContext`；不同 rank 使用各自的 rank-local shard。
创建或销毁 DataLoader 不会隐式启动或停止 producer。
内置 map-style dataset 可用
`LocalShardScope.contiguous(sample_count, rank_id=..., world_size=...)` 构造与
DataLoader 一致的连续 rank ownership，并以 immutable `range` 保存，避免为每个 index
常驻一个 Python int；scope digest 仍会流式扫描一次完整 ownership。该 helper 不检查自定义 sampler 或自定义
`_shuffle()`。使用这两类扩展时，调用方必须显式声明与 loader 稳定 ownership 完全一致的
完整 index 序列，不能把某一 epoch 的 sampler 子集当作 producer scope。

`CostManifest` 是跨 epoch、loader 和训练运行复用的持久随机访问层；producer 的进程内
cursor 和 in-flight 状态可以在 producer 重启后重建，已发布的 cost 不依赖 producer
或 DataLoader 继续存在。显式 producer 不使用 per-row claim；manifest 只保存 durable
per-index 状态和 rank-local session marker，不保存 epoch-specific shuffle 或 bucket 结果。
producer 默认将 256 个已计算 cost 合并为一次 JSONL/SQLite durable transaction，调用方可
用 `publish_batch_size` 在首批可见延迟与持久化吞吐之间显式取舍；最终不足一批的结果会在
完成前提交。
producer 与 reader 的等待、超时、重启和调度状态写入
`$ANYDATASET_HOME/logs/<run>/` 的持久运行日志，不混入 manifest。

`ManifestCostSource.cost_for()` 是 consumer-only：cache miss 时等待 producer 发布，等待受
`wait_timeout` 限制，绝不在 planner 或 DataLoader worker 中调用 `cost_row`、`cost_fn`，也不
隐式启动 producer。请求尚未发布的 index 时，reader 报告 index、producer state、published
frontier、请求 index 和等待阶段；超时、producer 失败或 manifest publish 失败都显式
抛错。不能用 `shuffle=False`、`ordered=True` 或跳过样本来静默掩盖 coverage 缺口；若需要
顺序 warmup，必须由调用方显式声明独立策略，并保留原有失败语义。

producer 假设吞吐高于 DataLoader 的 cost 消费吞吐。若 reader 经常等待，或某个 rank
显著落后，必须发出带 stage
归因的 warning。至少区分 `cost_row`、`cost_fn`、manifest publish、producer 调度和
DataLoader reader wait 的耗时，并记录 count/total/average/last、等待次数、rank-local
发布速率和实际 wait latency，让用户能定位慢点而不是看到静默退化。外部 coordinator
只有在能证明 raw index 单调连续前缀时，才可调用 `report_consumed()` 增加消费速率和
frontier lag telemetry；planner 不从 shuffle/bucket batch 的 `max(index)+1` 自动合成
watermark。producer 本身不做
DDP collective；跨 rank outlier 比较由 orchestrator 汇总这些带 rank 的结构化事件。

读取边界保持单向且批量化：planner 主进程声明 epoch/order，并对 planning window 或 bucket
pool 调用一次有界 `wait_for(indexes)`；它不为每个 index 发 production 请求，也不控制
producer 生命周期。DataLoader worker 只读取已规划的
payload sample，不创建 producer、不 claim 或写入 cost manifest；worker 重启不会触发 cost
重算。producer 的生命周期由训练或 workflow orchestrator 管理，DataLoader 的创建、销毁和
worker 数量变化都不会隐式启动、停止或改变 producer 的 whole-shard scope。

### Planner 语义

每个 sample cost 必须是正整数。`cost_aggregation="sum"` 是默认，约束选中样本 cost 之
和；opt-in 的 `cost_aggregation="padded_max"` 模式强制硬上限
`len(batch) * max(sample_cost) <= max_batch_memory`，适用于 tensor 被 padding 到最大
样本的工作负载。`cost_aggregation` 只定义 budget 可行性：在硬上限内，planner 最大化
有用 sample cost 之和。

- `max_batch_samples`：限制每个 planned batch 的样本数。
- `max_padding_ratio`：packing-efficiency 偏好。没有多样本候选满足时，fallback 可能
  选择浪费最小的可行 batch，但绝不超过所选 aggregation 的硬 budget。
- `planning_window`：planner 只维护有界 lookahead；提前结束 epoch 不读取 unseen tail
  的 cost。完整 epoch 必然读每个选中样本 cost 一次，所以昂贵 length 应持久化在 row
  metadata 中，而不是通过物化样本推导。
- `ordered`：是否保序。`False`（默认）从整个 planning window 自由挑选，早期 sample
  可以被饿死，只要最终全部发出；`True` 只取到达顺序的连续前缀（从窗口头开始）。
  两种都在硬预算内最大化有效 sample cost。物化等需要 dense prefix 推进的调用方使用
  `ordered=True`。
- `drop_oversized`：超出 `max_batch_memory` 的单样本处理方式。默认 `False`，发现
  `cost > budget` 时抛出 `ValueError`；设置为 `True` 时发出 `RuntimeWarning` 并丢弃该
  sample，planner 继续处理后续样本。丢弃会使输出变成稀疏子集，只适用于调用方明确接受
  缺失样本的普通 DataLoader；materializer 为保证输入 index 完整覆盖，始终要求保持
  `False`。
- `locality_window`：可选地把 dataset-owned index group 切成更小的 source-order
  window，再在每个窗口内复用同一个 planner，限制 cost 重排造成的跨文件随机读取；它
  不预读 payload，也不改变 rank sample ownership 或 batch 内部顺序。
- `length_bucket`：可选的 `anydataset.dataset.LengthBucketOrder`。它先把每个 rank-local、
  source-local（以及配置后 locality-local）的 index stream 切成至多 `pool_size` 个样本的
  pool，等待对应 cost 发布后按 cost 降序排列，再交给原有 budget planner。当前实现复用
  同一个 rank-local `CostReader` 的等待、失败传播和取消语义，并在 planner 自己的有界单线程
  executor 中完成 keyed join/sort；它不会再次执行 `cost_row` 或 `cost_fn`，也没有声称已经
  提供独立的跨进程 bucket runtime/API。pool 的 key 至少包含 `rank_id`、`epoch`、shuffle `seed`、locality window
  和 `pool_id`；它改变样本顺序，但不改变 `cost_aggregation`、padding、collate 或任何
  sample/source 契约。pool 是有界排序窗口而不是 batch 硬边界，planner 仍可在相邻 pool
  交界处按原规则 packing。
  bucket pool membership 和排序结果依赖 epoch/order，不写入 per-index `CostManifest`；需要
  持久化派生结果时使用独立、版本化的 bucket manifest。

长度分桶适合原顺序中长短样本交错、`padded_max` 无法把 padding 压进 budget 而频繁产生
singleton 的场景：

```python
from anydataset.dataset import LengthBucketOrder

# `reader` comes from an already-started rank-local CostProducer.
loader = (
    dataset.loading("cost_aware")
    .costs(reader, max_batch_memory=64_000)
    .batching(
        cost_aggregation="padded_max",
        length_bucket=LengthBucketOrder(
            pool_size=2_048,
            prefetch_pools=1,
        ),
    )
    .build()
)
```

分桶不再拥有独立的 cost producer。rank-local `CostProducer` 持续向前计算整个 local
shard；当前 bucket stage 复用同一个 `CostReader`，并在 planner 持有的有界单线程 executor
中等待 pool、完成 keyed join/sort，再把有序记录交给 planner。`prefetch_pools` 只限制派生
pool future 的有界队列和内存，不限制
whole-shard cost 计算，也不触发重复的 `cost_row` / `cost_fn`。首个 pool 的 cost 必须先可用，
因此首步仍可能等待；之后 producer、bucket stage 和 DataLoader 可以并行推进。
`shuffle_ties=True` 只在
相同 cost 之间用 `seed` 和 `epoch` 做确定性打散。

普通 `cost_aware` 和 `locality_aware` 的 DDP 默认都使用
`distributed_plan_sync="epoch"`。它在首个 batch 前完成整轮 rank-local 规划、tail 对齐和
observer preflight；首个 batch 之后不再进入 planner collective，因此不会与模型 collective
因 rank-local DataLoader 预取节奏不同而交错。`"window"` 在单 rank 下仍可用于本地流式规划；
当前没有独立 planner process group，world size 大于 1 时显式拒绝该模式。

epoch 模式的进入顺序固定为
`mode agreement -> setup -> rank-local plan/count -> final preflight -> first yield`：
setup 会先同步 `refresh`、reader epoch 声明和其他 rank-local 可失败操作；随后 planner
完整物化本 rank 的 plans（其中包含首个以及后续有界 reader wait），再通过 plan-count
collective 做尾部裁剪或在 `drop_distributed_tail=False` 时报告短缺。accepted-plan observer、
告警和其他首 yield 前操作完成后，final preflight sentinel 才允许任何 rank yield。每个
loader iterator 还会把 dataset 类型、audit name、epoch/iteration、seed/shuffle、sampler、
cost/planner/bucket/tail 配置编码为稳定的 `plan_identity`，并压入已有的 mode agreement；
rank 间 identity 不一致会在消耗任何 plan 前共同失败。该 identity 不包含 rank 或进程地址，
也不调用可能触发 I/O 的 dataset 方法；CostManifest 自身的 rank-local identity 仍由
CostReader 校验。

需要跨 dataset loader 和 materializer 复用 planner 参数时，使用公开的不可变
`anydataset.dataset.CostBatching`；它只包含 `cost_aggregation`、`planning_window`、
`max_padding_ratio`、`ordered` 和 `drop_oversized`，不开放 sampler、collate 或
tail-drop 所有权。
`LengthBucketOrder` 在配置层是独立的 ordering 参数，不属于 budget planner 参数；运行时它
复用 `CostReader` 的 durable completion、取消和错误传播，不拥有独立的 producer 或 cost
manifest。其单线程 pool executor 只做有界的读侧预取和排序。

### DDP 分布式规划

没有自定义 sampler 时，dataset 在单个 `shuffle` 标志后构建 rank-local read plan，
`shuffle=False` 把 `N` 个样本按固定宽度 `ceil(N / W)` 分成连续块：rank `r` 读取
`[r * ceil(N / W), min((r + 1) * ceil(N / W), N))`；当 `N` 较小时，尾部 rank
可以为空。source-owned group 仍作为批读取边界保留，只在 rank 块的首尾裁剪。
`shuffle=True` 先按同一个 canonical rank 块确定 ownership，再只在该 rank 的 groups
内按当前 epoch 打散；因此每个 rank 的样本集合与 `shuffle=False` 相同，不会因 seed
或 epoch 跨 rank 移动。
这些规则只描述当前 epoch 的 rank-local read order；cost producer 的 scope 始终是该 rank
声明的整个 local shard，不随 epoch sampler 子集、shuffle seed 或 planner window 改变。
分布式规划从不把 planned batch 重新分配给其他 rank。`StoreDataset` 覆盖该私有 plan：
`shuffle=True` 仍按 payload shard group 保持 locality，但以真实 canonical sample index
与 rank 块求交后再打散；sidecar bucket 的排列即使交错，也不会改变 rank ownership。跨 rank
只裁剪 rank 块边界上的 payload group，planned batch 仍保持 shard-local。

`distributed_plan_sync="epoch"` 是 DDP 默认且当前唯一支持的多 rank 模式：每个 iterator 在
首个 batch 前生成 rank-local plans、按最短 rank 裁剪，并完成所有可能抛错的 accepted-plan
observer 调用和失败 sentinel。失败 rank 随后重抛本地异常，其他 rank 显式报告远端规划失败。
DataLoader 可能提前为 worker 队列耗尽 batch sampler，因此不能把任何 planner collective 放在
首个 yield 之后；否则它可能与另一个 rank 正在执行的模型 collective 次序错配。

`distributed_plan_sync="window"` 只保留单 rank 本地流式语义。重新支持多 rank window planning
需要独立的 planner process group 和明确的生命周期；在此之前，world size 大于 1 时会在首个
planner collective 前报错。`distributed_plan_window` 因而只影响显式单 rank window 模式。

默认 process group 没有为 planner loader 自动分配独立的 collective lane。一个训练进程若有
多个 distributed DataLoader，所有 rank 必须以完全相同的 loader 顺序创建 iterator 并进入
上述 planner collectives（包括 materializer 产生的 loader）；不要让某个 rank 提前迭代第二个
loader，或让一个 rank 的模型 collective 插入另一个 rank 的 planner collective。`audit_name`
和 `plan_identity` 能尽早报告配置错配，但不能修复不同的 collective 顺序；需要并行/乱序
planner 时应为它们提供独立 process group，当前实现明确不支持该用法。

自定义 dataset 的 `_shuffle()`、`_planning_length()` 和 sampler hook 如果内部使用
collective，必须保证所有 rank 以相同顺序进入，并在进入 collective 前完成相同的本地校验。
库可以同步标准 setup/plan/preflight 阶段的失败，但不能替第三方 hook 重新编排一个已经开始
的 collective；hook 在 collective 前单边抛错仍属于调用方的 DDP 契约违规。planner identity
对任意第三方 sampler 只记录类型和调用方声明的稳定配置，不会自动迭代并序列化其
ownership/index 内容；分布式调用必须通过 `sampler_identity` 或 `planner_identity()` 显式声明
rank-invariant ownership/order。该声明或 hook 必须是纯的、非阻塞的 metadata 查询，不能在内部
进入 collective；runtime 内建的 selected/source sampler 会生成完整选择集合的稳定摘要，
快照 caller-mutable sequence，并让 `range` / compact resume indexes 复用 O(1) 或缓存摘要；
`num_shards` 进入 identity，`shard_id` 不进入 identity，因此 materializer 路径无需绕过该
fail-closed 校验。

初始化真实 multi-rank process group 后，`ANYDATASET_SHARD_COUNT` /
`ANYDATASET_SHARD_INDEX` 只能保留与 `(world_size, rank)` 完全一致的值；遗留、部分或冲突
override 由 planner 首个 configuration sentinel 同步成全 rank 失败；构造期间先使用 PG
topology，因此错误不会覆盖 ownership，也不会让健康 rank 单独进入 collective。generic rank
resolver 本身不隐藏 collective。single-rank isolated
materializer/filter worker 是显式例外：其 model group 保持 `(1, 0)`，数据仍使用外层 worker
的 private shard override。

对 `padded_max`，保留的 plans 会在首个 batch 前按 padded cost 稳定排序，让相同 cost 分位在
跨 rank 的同一 step 执行而不移动 batch 到其他 rank。默认 `sum` 模式保持 rank-local plan 顺序。
设置 `ANYDATASET_DEBUG_DDP_PLANS=1` 可记录每个 DDP planning chunk 同步前后的状态。

每个分布式 epoch 前调用 `loader.set_epoch(epoch)` 推进 shuffle。loader 也通过
PyTorch 的 `batch_sampler.sampler.set_epoch(epoch)` 契约暴露该能力，让 trainer 框架可以
自动推进 dataset-owned ordering。

### Schema 与 collate

`Schema` 把每个 `(Role, Modality)` 引用映射到训练 batch 需要的 views 和 metadata。
`collate_fn(schema)` 选择这些字段并返回 `SchemaBatch`；它不隐式补缺失字段。

```python
from torch.utils.data import DataLoader

from anydataset.dataset import collate_fn
from anydataset.types import AudioReq, AudioView, Modality, Role

schema = {
    (Role.DEFAULT, Modality.AUDIO): AudioReq(
        views=frozenset({AudioView.WAVEFORM}),
    )
}

loader = DataLoader(
    dataset,
    batch_size=16,
    num_workers=4,
    collate_fn=collate_fn(schema),
)
batch = next(iter(loader))
```

`SchemaBatch.sample` 与单个 `Sample` 逻辑结构相同，每个字段被 batch 化。形状匹配的通用
tensor 直接 stack；只有最后一维变化时 padding 该维并记录在 `SchemaBatch.masks`。codec view
有更严格的 per-sample 形状 `[frame, codebook]`：frame 轴被 padding，产生
`[batch, frame, codebook]` 和 `[batch, frame]` mask。mapping view 递归 collate，key 和
sequence length 必须一致；其他值以 list 返回。

structured audio mapping 只有精确 key set 才进入专用 collate。semantic-acoustic 的
frame-aligned 两路共享 temporal mask；fixed-length acoustic 轴保持固定 shape，只由
semantic 轴产生 mask。semantic-global 同样只 pad semantic 轴并直接 stack fixed global
轴。旧的 `{"semantic_codes": ..., "acoustic_codes": ...}` mapping 不做静默兼容。

schema 字段必须存在于 batch 中每个 sample。在 preset parser 或 dataset transforms 中
把值转成 tensor 并统一 dtype/device，再进入 collation。

## 相关文档

- [模块二：物化](02_materialization.md)——view 转换与模态增加物化，store 语义。
- [模块三：过滤](03_filtering.md)——过滤规则与 decision cache。
- [性能说明](../performance.md)——cost planner、store reader、进程模型的性能边界与基准。
- [日志说明](../logging.md)——source/materializer/filter 的 run 日志布局。
- [公共 API 边界](../public_api.md)——稳定 public API 与内部实现边界。
