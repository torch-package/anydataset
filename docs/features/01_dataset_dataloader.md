# 模块一：通用 anydataset 定义与 cost-aware dataloader

本模块覆盖 `anydataset` 的基础数据模型：物理来源（`Spec`/`Source`）、canonical
`Sample` 结构、字段选择（`Schema`/`View`/`Meta`）、universe/selection 语义，以及
cost-aware 动态 batch 的 dataloader（planner、DDP 同步、只读 cost、locality）。

相关模块文档：

- [模块二：物化](02_materialization.md)——模态增加与模态 view 转换的物化
- [模块三：过滤](03_filtering.md)——过滤规则、decision cache 与在线替换

## 核心目标

把物理数据来源、数据集字段映射和训练时字段选择分开。数据集读取阶段尽量保留事实，
训练阶段再由用户用 schema 明确声明需求。

# ``cost_reader`` reads a manifest populated by the standalone producer.
# ``planner_group`` is created by the training orchestrator before any loader
# iterator is entered; it contains the same ranks as the model process group.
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
`UNIST`、`SEED_TTS` 和 `WMT19`，默认均为 map-style，通过 `AnyDataset.preset()` 创建。Emilia 另提供
显式 `Emilia(...).streaming()` iterable 视图。新增 preset 时只把物理
`Spec` 和 raw row 到 canonical `Sample` 的映射放进 preset；过滤、模型编码、训练采样
权重等业务规则留在调用方或更高层模块。Hugging Face `streaming=True` 必须显式开启。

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
Hugging Face `streaming=True` 在 `Source.HF` 入口显式开启流式读取；需要可索引本地数据时使用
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
样本。cost 输入只有两种：

- `None`：单位 cost，固定大小 batch。
- 只读 `CostSource.get(index)`：通常使用 detached `CostReader` 或
  `ManifestCostSource`，读取独立 producer 已发布的结果。缺失时有界等待或报错。

loader、materialization 和 translation 均拒绝 callable、`CostSpec`、整数序列、
一次性 iterable 和仅有 `cost_for()` 的对象。cost callback 只属于独立运行的
`anydataset-cost-producer`，按完整 rank-local scope 计算并持久化；不由 loader 启动，
也不根据 reader 请求现场补算。`CostSpec.from_row()` 和 `from_sample()` 都是 producer
声明。已发布 cost 在 identity 不变时可跨 epoch、loader 和训练运行复用。

cost 的 identity 至少包含 dataset revision、稳定 sample identity、cost 函数/row schema
版本、会影响结果的 tokenizer/codec/model/runtime 版本，以及 `rank_id`、`world_size` 和
`sharding_version`。这里的 cost 语义是 rank-local：即使两个 rank 的样本 cost 数值相同，也
不能省略 rank scope 后跨 shard 复用。epoch 和 shuffle seed 不是 cost identity 的一部分，前提
是 cost 函数本身不依赖它们。

```python
# ``cost_reader`` reads a manifest populated by the standalone producer.
# ``planner_group`` is created by the training orchestrator before any loader
# iterator is entered; it contains the same ranks as the model process group.
dataset = AnyDataset(spec, parse_fn=parse)
dataloader = (
    dataset.loading("cost_aware")
    .costs(
        cost_reader,
        max_batch_memory=64_000,
    )
    .batching(
        cost_aggregation="padded_max",
        planning_window=256,
        distributed_plan_sync="window",
        planner_process_group=planner_group,
        shuffle=True,
    )
    .runtime(collate_fn=collate, num_workers=4)
    .build()
)
```

对 store-backed dataset，独立 producer 的 row-domain callback 收到 manifest row，
因此可以在不加载音频 tensor 的情况下读取长度元数据。loader 只读取发布后的整数 cost。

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
    .costs(cost_reader, max_batch_memory=64_000)
    .batching(shuffle=True, planner_process_group=planner_group)
    .runtime(collate_fn=collate, num_workers=4)
)

config = plan.effective_config()
dataloader = plan.build()
```

`locality_aware` 当前使用 2,048-sample planning 和 locality windows；这些窗口只限制 planner
的内存、排序和请求粒度，不限制 producer 的进度。显式启动的 producer 会独立向前扫描完整
rank-local shard；调用方需要接受首个窗口的 cost 等待。多卡时该 preset 默认使用
`distributed_plan_sync="window"`；训练 orchestrator 需要先创建独立的 planner process
group 并传入 plan。每次 iterator 开始时，各 rank 需要在模型 collective 尚未开始或已静止的
协调点按相同顺序进入 preflight；一次 default-group 声明握手验证 planner group 身份，之后
只在 planner group 上同步首个有限窗口，不会改变 producer 的 whole-shard scope。需要复用
跨任务 cost 时，同一 rank 的多个 loader 应共享
相同 identity 的 `CostManifest` / `CostContext`；不同 rank 使用各自的 rank-local shard。
创建或销毁 DataLoader 不会隐式启动或停止 producer。

`CostManifest` 是跨 epoch、loader 和训练运行复用的持久随机访问层；producer 的进程内
in-flight 状态可以在 producer 重启后重建，已发布的 cost 不依赖 producer
或 DataLoader 继续存在。显式 producer 不使用 per-row claim；manifest 只保存 durable
per-index 状态和 rank-local session marker，不保存 epoch-specific shuffle 或 bucket 结果。
producer 默认将 256 个已计算 cost 合并为一次 JSONL/SQLite durable transaction，调用方可
用 `publish_batch_size` 在首批可见延迟与持久化吞吐之间显式取舍；最终不足一批的结果会在
完成前提交。
producer 与 reader 的等待、超时、重启和调度状态写入
`$ANYDATASET_HOME/logs/<run>/` 的持久运行日志，不混入 manifest。

`ManifestCostSource.get()` 是 consumer-only：cache miss 时等待 producer 发布，等待受
`wait_timeout` 限制，绝不在 planner 或 DataLoader worker 中调用 `cost_row`、`cost_fn`，也不
隐式启动 producer。请求尚未发布的 index 时，reader 报告 index、producer state、published
frontier、请求 watermark 和等待阶段；超时、producer 失败或 manifest publish 失败都显式
抛错。不能用 `shuffle=False`、`ordered=True` 或跳过样本来静默掩盖 coverage 缺口；若需要
顺序 warmup，必须由调用方显式声明独立策略，并保留原有失败语义。

producer 假设吞吐高于 DataLoader 的 cost 消费吞吐。若 reader 经常等待、published frontier
落后消费 watermark，或某个 rank 显著落后，必须发出带 stage
归因的 warning。至少区分 `cost_row`、`cost_fn`、manifest publish、producer 调度和
DataLoader reader wait 的耗时，并记录 count/total/average/last、等待次数、rank-local
发布与消费速率和 frontier lag，让用户能定位慢点而不是看到静默退化。producer 本身不做
DDP collective；跨 rank outlier 比较由 orchestrator 汇总这些带 rank 的结构化事件。

请求边界保持单向且批量化：planner 主进程向 producer/reader 发送 index pool、epoch/order
声明和精确 index 消费进度（另保留诊断用 high-water mark），不为每个 index 发 IPC 请求。
shuffle/分桶不会把 `max(index) + 1` 当成连续覆盖。DataLoader worker 只读取已规划的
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

loader = (
    dataset.loading("cost_aware")
    .costs(cost_reader, max_batch_memory=64_000)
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
中等待 pool、完成 keyed join，排序与最终组 batch 分别交给 CPU 子进程。专用的跨进程 bucket request
runtime/API 尚未提供。`prefetch_pools` 只限制派生 pool future 的有界队列和内存，不限制
whole-shard cost 计算，也不触发重复的 `cost_row` / `cost_fn`。首个 pool 的 cost 必须先可用，
因此首步仍可能等待；之后 producer、bucket stage 和 DataLoader 可以并行推进。
`shuffle_ties=True` 只在
相同 cost 之间用 `seed` 和 `epoch` 做确定性打散。

普通 `cost_aware` 和 `locality_aware` 的 DDP 默认都使用
`distributed_plan_sync="window"`。训练 orchestrator 在正式训练开始前创建独立 planner
process group（不能在第一次 DataLoader iteration 中隐式 `new_group()`），并通过
`planner_process_group=...` 注入。每次 iterator preflight 会在静止的 default group 上执行一次
跨 rank 声明握手，因此多个 loader 必须在所有 rank 上按相同顺序启动，且该握手不能与模型
collective 并发。每个窗口只消费有限数量的 rank-local plans，再在 planner group 上完成
count/preflight；因此首步不会遍历整个 local-shard，后续 planner collective 不占用 default
model group。缺少 planner group 时直接报错，不会退化到 epoch 全量扫描。

显式设置 `distributed_plan_sync="epoch"` 仍可用于保守运行；它会在首个 batch 前生成完整
rank-local plans，并把 plans 按帧 pickle 到进程临时目录，仅在回放时保留一个反序列化
plan。pickle 直接流式写入/读取 spool，单个序列化 plan 限制为 16 MiB，避免单帧重新形成
无界内存峰值。该模式要求 plan 可 pickle；临时磁盘 spool 在 iterator 关闭时删除，并以
warning/audit 标出完整 rank-local planning。无法 pickle 的 plan 会沿 rank-synchronized
planning error 路径失败。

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

`distributed_plan_sync="window"` 是多 rank 的默认流式模式：每个 iterator 按
`distributed_plan_window` 分块生成 rank-local plans，在 planner process group 上做 count、
tail 对齐和每个 window 都必须进入的 preflight。preflight 即使没有 observer 也会执行，
因此每个 window 有固定的一次额外 planner collective 开销；这是为了让某个 rank 的
warning、audit 或 balance-key 异常不能改变其他 rank 的 collective 路径。这些 collective
只使用 planner group，不复用 default model group。`distributed_plan_sync="epoch"` 是显式的
全量保守模式，其首步延迟等于完整 rank-local planning 时间。

`drop_distributed_tail=True` 是默认值：window 模式的每个窗口对齐到 `min(counts)`，各 rank
只发出共同拥有的 batch 数，尾部多出的完整 batch 被丢弃。丢失只可能发生在尾部，且**不需要
全盘 planning**：终止条件直接来自每个窗口的 count collective（在 yield 之前完成），某个 rank
一旦在本窗口耗尽，本窗口就是最后一个窗口——epoch 到此结束，其它 rank 本窗口已 plan 但未发出
的 batch 被丢弃。因此预取深度很小（例如 `distributed_plan_window=2`）也不会挂住，只是丢弃
窗口更小、警告更频繁。丢弃不是静默的：每次截断都会发出
`RuntimeWarning`、写入 `$ANYDATASET_HOME` 下的 run severity log（`warnings.log`）、并发出
`plan_sync_truncated` audit 事件和 `cost_plan_rank_tail_truncated` 日志事件，携带 `counts`、
`kept_count`、`count_skew`、`dropped_batches`（本窗口跨 rank 合计）、`local_dropped_batches`
和 `epoch_ended_early`。未 plan 的剩余部分不在计数内——这正是"不扫全盘"的代价，警告不会
声称知道完整 epoch 的丢失总量。首个窗口就出现零 batch（空 rank、或 world size 大于数据集）
仍然直接失败：等步数只能是零步 epoch，静默训练零步比报错更糟。

`drop_distributed_tail=False` 是 opt-in 的保留覆盖模式：rank-local batch 数出现偏差时，planner
把较少一侧已经满足预算的 batch 进一步拆分到当前窗口的最大 batch 数。拆分不会复制/丢弃
sample、不会跨 rank 移动 ownership，也不会提高 `sum` 或 `padded_max` 的显存上限。代价是它
要求所有 rank 在同一个窗口耗尽，否则某个 rank 需要从 0 个 plan 拆出 batch——这是不可能的。
此时 planner 明确失败并建议增大 chunk、减少 rank，或由训练 orchestrator 显式支持 uneven
input；它不会生成空/重复 batch。

`distributed_plan_sync="epoch"` 是显式的全量保守模式，要求在首个 batch 前生成完整 rank-local
plans 并做一次 count 对齐。它仍要求原生 batch 数相等，且任何零 batch rank 都直接失败，因为
磁盘 spool 不能在不做第二次全量保留的情况下安全改写 batch 边界。

独立 planner group 只隔离通信载荷，不解除 NCCL 对多个 process group 的全局 collective
顺序要求。orchestrator 必须让所有 rank 以相同 loader/window/model 顺序推进，不能从不同
线程并发执行 planner 和 model collective；异步 collective 必须在进入另一个 group 前
完成。多个 loader 必须在所有 rank 上使用相同启动与消费顺序。提前停止时也必须在所有
rank 的静止边界协调后再关闭 iterator；单个 rank 的 `GeneratorExit` 只释放本地 planner、
bucket executor 和 reader wait 资源，不会也不能独自进入 cancellation collective。若某个
rank 根本不再进入下一窗口，库内无法把缺席的 collective 自动转换成无阻塞取消。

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
