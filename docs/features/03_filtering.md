# 模块三：过滤、decision 与在线替换

过滤为完整 `DatasetUniverse` 中的每个样本物化一个 decision。它不复制 payload，
也不把选中样本作为下一个操作的输入全集。label 只在读取边界形成 `Selection`，最终
数据集统一是 `SelectionView`。

## 规则契约

`FilterRule` 保存不可变的规则 identity 和零参数 predicate factory。factory 在实际
执行进程中构造 predicate；predicate 接收完整 canonical `Sample`，返回：

- `True` / `False`，归一化为 `accept` / `reject`；
- 字符串 label；
- 枚举的字符串 value，或非字符串 value 对应的成员名；
- `FilterDecision(label, metrics)`。

`name` 是显示名称，也参与 identity。模型、阈值、解析或预处理语义变化时，调用方必须
更新 `rule_id`、`version` 或 `content_id`；库不会从 Python callable 自动推断变化。

当 filter 的结果要成为下游 materializer 的物理输入时，bind 时提供稳定的上游
`input_id`，再使用 `DecisionView.selection_id`。该 ID 稳定组合上游 input、rule identity
和 terminal labels，不依赖 factory `repr`：

```python
decisions = quality_rule.bind(
    dataset_factory=translated_text_factory,
    input_id="translated-text-v3",
    labels="accept",
)
speech_input_id = decisions.selection_id
```

## 阻塞入口

普通离线训练集可以直接使用 `apply()`：

```python
from anydataset.filter import FilterRule


train = FilterRule("quality-v2", quality_factory).apply(
    dataset_factory=dataset_factory,
    labels="accept",
    device="cpu",
    batch_size=256,
)
```

这个入口内部只组合 `bind -> produce 到当前 universe 完成 -> open`，返回固定
`SelectionView`。返回数据集不持有 rule、counts、metrics 或 cache path。

## 显式生成与读取

需要增量生产、后台生产、状态、重新选 label、metrics 或 live reader 时保留 `DecisionView`：

```python
decisions = FilterRule("quality-v2", quality_factory).bind(
    dataset_factory=dataset_factory,
    labels="accept",
    max_new_samples=100_000,
)

status = decisions.status()
while status.completed_samples < status.total_samples:
    handle = decisions.start(
        device="cpu", batch_size=256, num_workers=2
    )
    status = handle.wait(timeout=3600)

print(status.counts)
with decisions.open() as train:
    first = train[0]
with decisions.select("review").open() as review:
    first_review = review[0]
```

同步 workflow 可以把 `start()` / `wait()` 两行替换成参数相同的
`produce()`。一次有界调用最多发布下一个缺失 window。`DecisionStatus` 报告本次观察：

- `total_samples`：本次观察到的 universe 长度；
- `completed_samples`：已发布的连续前缀；
- `counts`：该前缀全部 terminal labels 的不可变计数，与当前选择 labels 无关；
- `sealed`：source 已 sealed 且 decision 完整覆盖；
- `writer_active`：内核 producer 锁当前是否被独占，不以锁文件存在判断。

pending 数量直接相减得到。增长 source 在 status 返回后仍可能追加，所以 status 不提供
`complete` 别名；未 sealed 且没有 writer 只表示当前空闲，并不表示失败。

`open()` 固定本次打开时的已发布前缀；已经打开的 reader 不增长。`open_live()` 返回
dataset 层统一的 `LiveMapStyleABC`，支持 `refresh()`、`sealed`、
`wait_until(count, timeout=...)` 和 `close()`。refresh 同时推进 source segment 与
decision publication；两次刷新之间，len、索引和 metadata 使用固定可见前缀。
越界访问立即报错；只有显式 wait 接口会等待未来发布。各阶段独立 start，外部可以随时
读取已发布中间结果或查询 status。

一对一物化数据已经具备完整 payload、但原 source cache 只读时，用稳定的
`DecisionSource` 直接定位已提交 decision catalog，再把 decision index 映射到物化
universe：

```python
from anydataset.dataset import DatasetUniverse
from anydataset.filter import DecisionSource


decisions = quality_rule.bind(
    dataset_factory=source_factory,
    input_id=source_spec.id,
    source=DecisionSource.dataset(
        SourceDataset,
        catalog_id=source_spec.id,
        spec=source_spec,
    ),
)
selected = decisions.map_selection(
    DatasetUniverse(translated),
    follow=False,
)
```

这条路径不构造 `dataset_factory`，因此不会触发原 source 的 prepare、cache lock 或其他
副作用；读取只涉及已有 decision catalog、lineage sidecar、generation 元数据和已有
`.lease` 上的只读共享锁。target 通过稳定 `sample_id` 与 decision source 关联，可以是
稀疏子集，也可以使用不同的 dense 顺序。fixed mapping 冻结打开时的 catalog，尚未发布
decision 的 target ID 不选中；live mapping 同时跟随 target 和 decision catalog，这些 ID
保持 unresolved，后续 producer 提交后才追加到可见 index。

旧的完整 filter generation 没有持久化 `sample_id` lineage，不能再按 dense position 猜测
跨 store 对齐关系。source-free mapping 要求先由 `DecisionView.produce()` 非破坏地发布或
补齐 decision catalog 的 lineage sidecar；原 generation 和 source 都保留不动。

多规则使用 `pipeline.bind(..., source=...).map_selection(universe, follow=...)`，所有 stage
都映射到同一个完整 target universe 后求交集。绑定后的 pipeline 可直接交给 materialized
reader；materializer 只认识通用的可选 index map，不包含数据集或 filter 专属分支。
当多个 pipeline 来自不同 catalog（例如原始 source 与后续 waveform）时，用
`BoundSelection(target_factory, pipelines)` 把它们映射到同一个 target universe 后求交集。
materialized binding 的 `segment_catalog_id()` 可在不打开 store 的情况下构造
`DecisionSource.segment_catalog(...)`，因此后处理决策也不需要回读上游 source。

如果 factory 返回上游 `SelectionView`，producer 会解开它并扫描完整 universe；最终
reader 再把上游 selection 与本规则 selection 有序相交。因此上游 label 不改变本规则
覆盖范围和 identity。把同一 decisions 映射到物化输出时使用 source `sample_id`；物化
输出可以只包含 source 的一部分，也可以重新编号自己的 dense index。

## 多规则组合

`FilterPipeline` 只组合已经发布的 decisions，并在最终读取边界求有序交集：

```python
pipeline = (
    FilterPipeline()
    .append(language_rule, labels="accept")
    .append(quality_rule, labels=("accept", "review"), metrics=True)
)

with pipeline.open(
    dataset_factory=dataset_factory,
    input_id="wmt19-spec-and-policy-v1",
    max_new_samples=100_000,
) as selected:
    consume(selected)
```

每个 stage 仍覆盖同一个完整 universe；前一 stage 的选择不会缩小后一 stage 的 predicate
输入。`metrics` 是 stage 的 decision-catalog 属性，必须与生产该 stage 时的绑定值一致；
`input_id` 和 `max_new_samples` 是整个 pipeline 的共享 catalog contract，也必须与生产时一致。
这些参数只用于读取已发布 decisions，`FilterPipeline.open()` 不会调用 predicate 或生产缺失
的 decisions。需要生产时分别保留各 stage 的 `DecisionView`，按相同 contract 调用
`produce()` 或 `start()`。
pipeline 的最终交集成为下游物化输入时，使用 `BoundFilterPipeline.selection_id`；它按 stage
顺序稳定折叠每条 rule identity 与 labels，workspace 不需要读取私有 stage 字段自行拼接。

## Metrics 审计

metrics 是 complete decisions 的属性，不属于选中 payload dataset：

```python
from anydataset.filter import FilterDecision


def metric_factory():
    return lambda sample: FilterDecision(
        label=is_good(sample),
        metrics={"score": quality_score(sample)},
    )


decisions = FilterRule("quality-score-v2", metric_factory).bind(
    dataset_factory=dataset_factory,
    metrics=True,
)
status = decisions.status()
while status.completed_samples < status.total_samples:
    status = decisions.produce(device="cpu")

for record in decisions.iter_metrics():
    export(record.sample_id, record.label, record.metrics)
```

`iter_metrics()` 只允许在 `metrics=True` 的绑定上调用。迭代开始时固定 published prefix，
按 universe 顺序遍历所有 labels，不受 `DecisionView.labels` 影响。每行是冻结的
`DecisionRecord(sample_id, label, metrics)`；需要当前 dense 坐标时使用 `enumerate()`。

metrics 必须是字符串 key 的 JSON mapping，拒绝 NaN 和 infinity。Parquet columns、
manifest、generation 和 lease 都是私有持久化细节；对外导出只依赖 `iter_metrics()`。

## Cache、publication 与 resume

运行时把每个 window 写成 immutable filter generation，再原子发布 append-only decision
catalog entry。reader 只观察 committed prefix，并在读取一个 window 时持有 generation
lease。catalog schema、generation identity 和现有 Parquet schema 不因 Python 2.0 API
清理而改变。

扫描过程先写私有 resume fragments。失败重试会校验并复用完整 fragment，所有样本覆盖后
再回放生成最终 partition。发布后 writer 清理未引用且未被 lease 的旧 generation；catalog
引用的 generation 是已提交 decision 数据，不属于普通 cleanup 候选。公共 API 不暴露
cache path、metrics path 或基于路径的 generation cleanup。

`FilterRule.apply(..., permissions=...)` 与 `FilterRule.bind(..., permissions=...)` 接受
`WritePermissions(file=..., directory=...)`；绑定后的 `DecisionView` 在 `produce()`、多进程
fragment 写入和 catalog 发布中复用该 requested 值。resume fragment、generation 等普通
cache 文件、decision catalog、lineage sidecar 和 catalog lock 都受进程 `umask`、default
ACL 和文件系统语义约束；`None` 使用各操作的默认 requested mode。文件至少包含 owner
`rw`（`0o600`）、目录至少包含 owner `rwx`（`0o700`）
的要求只校验 requested 值。resume metadata 会记录该值，续跑传入不同值时在复用 fragment
前显式报错，但不记录或校验 `umask`；需要 effective mode 一致时应保持 launcher 的 `umask`
稳定。它不 chmod 既有路径，只覆盖 anydataset 创建的 decision cache、resume、generation 和
lock，不控制 predicate/provider 自行创建的文件或 structured runtime logs。

完整 universe identity 与 rule identity 一起决定 cache。application-owned logical dataset
没有 `universe_id()` 时必须传非空 `input_id`，且在内容、顺序或 `sample_id` 集合变化时更新。
selection labels、选中数量与上游 filter generation 不进入 identity。
这是 decision cache identity；当 selection 成为下游物化输入时，必须改用上述
`DecisionView.selection_id`。

## Batch、多设备与进程

predicate 可实现 `call_batch(samples)`。返回值必须是有序 sequence，长度与输入完全一致。
predicate OOM 会递归拆 batch 并保持输入顺序；非 OOM 异常直接向上暴露。

默认单条仍 OOM 时终止。允许排除无法评估的样本时，在规则上显式配置：

```python
rule = FilterRule("quality", predicate_factory, oom_reject_limit=8)
decisions = rule.bind(dataset_factory=dataset_factory, input_id="source-v1")
```

`oom_reject_limit=N` 允许每个 predicate worker 连续拒绝最多 N 条单样本 OOM；
第 N+1 条仍抛出原 OOM，不写拒绝决定。任意成功的 predicate 计算会重置连续计数，
worker 重建也会重置，因此这是单次 worker 执行的保护，不是跨重启的失败预算。
批量先二分到单条；scalar、batch、prepared 推理回退均支持该策略。模型 factory 初始化、
数据读取、独立 preparation、非 OOM 异常及进程崩溃不转成 reject。

启用后 `bind()` / `apply()` 自动保存 metrics；拒绝记录的 label 为 `reject`，metrics
包含 `reason="oom"` 和 `error_type`。`iter_metrics()` 可读取 stable sample ID 与原因；
成功返回的普通 bool/label 补空 metrics，已有 `FilterDecision.metrics` 保持原值。
直接构造 `DecisionView` 时必须设置 `metrics=True`。已提交的拒绝与其他 decisions 一样
参与断点恢复和缓存复用。阈值进入 rule/cache/selection identity；改变阈值不会复用旧决定，
省略参数保持原来的严格行为与 cache identity。换设备重新评估已拒绝样本时，更新 rule version。

模型-backed predicate 还可以实现可选的 prepare_batch(samples) 和
score_prepared(prepared)。过滤 worker 会在当前批次执行 score_prepared() 时，
用一个有界后台线程准备下一批；这只把 predicate 明确暴露的 CPU 准备阶段与当前
推理重叠，不会并发执行两个模型推理。首批准备仍在 worker 主线程完成，以保持模型和
设备初始化语义。prepared 推理发生 OOM 时回退到普通 call_batch() 的递归拆批路径；
不实现该协议的 predicate 完全沿用同步行为。

首批之后，同一个 predicate 实例会在 worker 线程执行 `score_prepared()` 的同时，在
单个后台线程执行下一批 `prepare_batch()`。因此 preparation 必须是 CPU-only、线程安全，
且不能修改推理使用的模型状态；OOM fallback 期间它还可能与一次重新 preparation 短暂并发。

`device="auto"` 使用 PyTorch 可见的全部 CUDA，或在 CUDA 不可用时使用 CPU，并遵守
`CUDA_VISIBLE_DEVICES`。spawn CUDA worker 只继承分配到的物理设备，并在进程内使用
`cuda:0`。可以显式传 `device="cpu"`，或传 `("cpu:0", "cpu:1")`、
`("cuda:0", "cuda:1")` 做多进程扫描。

默认 `Runtime.process_start_method="spawn"`，所以 dataset factory 和 predicate factory
都应是 module-level 可 pickle callable。过滤生产入口默认使用 `num_workers=2`、
`prefetch_factor=4`；不可进程传递的 dataset factory 必须显式使用 `num_workers=0`。
`num_workers` 控制每个执行进程的 DataLoader workers，`batch_size` 控制 predicate batch。
`commit_samples` 限制 resume fragment，
`max_shard_samples` 限制 Parquet shard，`write_workers/write_prefetch` 控制异步写入。

cache hit/miss、publication、进度、timing、OOM split、worker failure 和日志位置写入
structured runtime logs；不再用单独的 apply report 返回运维信息。

## 质量规则示例

文本/翻译质量规则需要审计 metrics 时使用显式 decision handle：

```python
from anydataset import AnyDataset, FilterRule, Lang, Preset
from anydataset.quality import QualityChain, Rule, TextQuality, TranslationQuality
from anydataset.types import Role


def dataset_factory():
    return AnyDataset.preset("wmt19", source_lang="zh", target_lang="en")


def quality_factory():
    return QualityChain(
        (
            Rule("source", TextQuality(role=Role.SOURCE, lang=Lang.ZH)),
            Rule("target", TextQuality(role=Role.TARGET, lang=Lang.EN)),
            Rule(
                "pair",
                TranslationQuality.from_preset(
                    Preset.WMT19,
                    source_lang=Lang.ZH,
                    target_lang=Lang.EN,
                ),
            ),
        )
    )


decisions = FilterRule("mt-quality-v2", quality_factory).bind(
    dataset_factory=dataset_factory,
    metrics=True,
)
```

speech quality 的用法相同。模型路径、阈值和 checkpoint revision 应进入明确 rule identity。
具体 flags 与阈值见 [`../speech_quality.md`](../speech_quality.md) 和
[`../translation_quality.md`](../translation_quality.md)。

## 在线低拒绝率安全网

`RejectReplaceDataset` 用于已经打开 accepted `SelectionView` 之后的罕见 CPU-only 拒绝。
它保持固定长度，用 look-ahead 或 accept buffer 替换拒绝样本，并在拒绝率过高时硬失败。
它不写 decision cache，也不进入离线规则 identity。频繁拒绝应进入离线 `FilterRule`，而
不是增大在线 buffer。完整语义见 [`../online_filter.md`](../online_filter.md)。

## 相关文档

- [Filter decision/cache 细节](../filter_cache.md)
- [物化](02_materialization.md)
- [在线替换](../online_filter.md)
- [公共 API](../public_api.md)
