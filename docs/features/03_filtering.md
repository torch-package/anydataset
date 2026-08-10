# 模块三：过滤——规则、decision cache 与在线替换

本模块覆盖 `anydataset` 的过滤能力：predicate 契约、入口（阻塞 `apply` / 生成-读取
`bind`+`produce` 配合 `open()` 固定视图与 `open_live()` 增长视图）、decision cache 与 identity、
质量规则，以及**一边生成一边读取**的在线替换与两种读取视图。

相关模块文档：

- [模块一：通用 anydataset 定义与 cost-aware dataloader](01_dataset_dataloader.md)
- [模块二：物化](02_materialization.md)

## 概述

一个 filter 为完整 `DatasetUniverse` 中的每个样本物化一个 decision。它不复制 payload、
不修改物理 `Spec` identity，也不缩小后续 transform 的输入；选中 labels 只在返回的
dataset 边界变成 `SelectionView`。

过滤规则通过零参数 factory 创建 predicate；factory 在实际执行过滤的进程里调用。
predicate 直接作用在当前 universe 的每个完整 canonical `Sample` 上，返回 bool、字符串、
枚举值或带 metrics 的 `FilterDecision`。库统一归一化为字符串 label，并为 universe 中
每个样本记录一个 decision。上游 selection 不缩小扫描范围；它只与新 decision selection
在最终 `SelectionView` 边界有序相交。

predicate 返回值归一化为字符串 label：

- `True` 变成 `"accept"`；
- `False` 变成 `"reject"`；
- `str` 直接使用；
- `Enum` 使用其字符串值（值非字符串时用枚举名）；
- `FilterDecision` 携带 label 加可选的 per-sample metrics。

## Predicate 契约

predicate 可选实现 `call_batch(samples)`；返回值必须是与输入等长、按位置对应的有序
sequence。未实现时仍逐样本调用 `__call__`。batched predicate 遇到 CUDA OOM 时会先
释放异常引用并清理 CUDA cache，再按原顺序递归二分 batch 重试；每个子 batch 都重新
校验输出契约。非 OOM 不重试，单样本仍 OOM 时原样抛出。resume index 会在任一路径运行
前移除，所以 batched predicate 永远不会收到已 commit 的行。

返回 `FilterDecision` 且 `metrics=True` 时，filter 同时缓存 per-sample JSON metrics：

```python
def metric_factory():
    return lambda sample: FilterDecision(
        label=is_good(sample),
        metrics={"score": quality_score(sample)},
    )


rule = FilterRule("quality_v2", metric_factory)

filtered = rule.apply(dataset_factory=dataset_factory, metrics=True, device="cpu")
rows = list(filtered.iter_metrics())
```

metrics 行包含当前 universe `index`、归一化 `label` 和用户 metrics payload。该 index
是 dense/local decision 坐标，不是稳定 sample-lineage 标识；一对一 rebase 用
`sample_id`。metrics payload 必须 JSON-serializable（字符串 key），NaN 和 infinity 被
拒绝。metrics 存储为固定三列 parquet shards（`index`、`label`、`metrics` JSON 文本），
这是公共 cache 契约；`iter_metrics()` 也是导出到数据库或对象存储的边界。filter 构造
不调用可插拔外部 sink，因为 retry 和 resume 重放需要 exactly-once 副作用协议。

## 入口总览

### 阻塞兼容：apply

```python
filtered = rule.apply(
    dataset_factory=dataset_factory,
    labels="accept",
    device="cpu",
)
```

`FilterRule.apply()` 阻塞直到 canonical Parquet generation ready，返回历史
`FilteredDataset` 表面（含 metrics 和 apply reports）。

需要 wall-clock 可观测性时用 `apply_with_report(...)`：

```python
applied = rule.apply_with_report(dataset_factory=dataset_factory, device="cpu")
filtered = applied.dataset
report = applied.report
```

`FilterApplyReport` 分离 dataset 构造、cache lookup/build 和 partition-read timings；
`logs_dir` 只在实际 build/rebuild 时非 None。`samples_per_second` 是 apply 调用吞吐。

### 生成-读取：bind / produce / open / open_live（推荐）

`FilterRule.bind()` 分离显式 decision 生产与读取视图，返回 `DecisionView`：

```python
rule = FilterRule(
    "quality_v1",
    quality_factory,
    version="parse-v3",
)
decisions = rule.bind(
    dataset_factory=dataset_factory,
    labels="accept",
    max_new_samples=100_000,
)
status = decisions.produce(device="cpu", batch_size=1024, num_workers=2)
with decisions.open() as train:      # 固定视图：固定已发布前缀
    first = train[0]
with decisions.open_live() as live:  # 增长视图：持续观察新发布窗口
    first = live[0]
```

每个 `produce()` 调用原子发布至多下一个缺失 decision window；`open()` 固定并拼接调用时
可见的最长连续已发布前缀（固定视图）；`open_live()` 返回观察增长的前缀（增长视图）。
已打开的固定 reader 永不增长，重开才能看到更新的 watermark；增长 reader 只增不减。
未发布后缀是 unresolved，不是 reject。`select()` 用不同 terminal label 复用同一批已发布
decisions，默认 label 是 `accept`。每个发布 window 保持输入 count、order 和 `sample_id`；
selection 是 terminal 的，可能返回更少样本。

同一个 `DecisionView` 连续调用 `produce()` 时，单设备执行会话按 device 复用同一个
predicate 实例，因此昂贵模型只初始化一次并跨 source segments 使用；切换 device 会创建
该 device 自己的实例。多设备模式仍在各 filter worker 内创建 predicate，避免把 GPU 模型
跨进程共享。

过滤不单独配置来源是否增长，而是继承 `dataset_factory` 返回对象的读取语义：factory 使用
上游 `open()` 时，过滤只面对该固定 segment 前缀；factory 使用上游 `open_live()` 时，
`DecisionView.open_live()` 同时跟随新增上游 segments 和新增 decision fragments。端到端动态
读取因此要求来源和过滤 reader 都使用 `open_live()`；任一侧使用 `open()` 都会固定该侧边界。

## 缓存与 identity

filter cache 写在 `$ANYDATASET_HOME/cache/filters/<dataset_id>/<rule_id>`。

```text
$ANYDATASET_HOME/
  cache/
    filters/
      <dataset_hash>/
        <rule_hash>/
          current.json
          generations/
            <generation_id>/
              rule.json
              partitions.json
              partitions/
                <label_hash>/
                  part-000000.parquet
                  part-000001.parquet
              metrics/
                metrics.json
                shards/
                  part-000000.parquet
              .lease
              .ready
        .<rule_hash>.resume/
          filter/
            decisions/
              <chunk-digest>.arrow
    decisions/
      <operation_hash>/
        catalog.json
    sources/
      <spec_id>/
        metadata.json
        .ready
```

`dataset_hash` 标识完整 universe。物理 dataset 由 dataset class、物理 `Spec`、完整
sample count 和 store manifest provenance 决定；`SelectionView` 只贡献其 universe，
不贡献 selection。因此 materializer input 或 provider version 变化通过 universe
provenance 选择新 filter cache，而不同 selection 不会。业务管理的逻辑输入用非空
`input_id` 版本化完整输入版本（内容、顺序或 lineage 变化时更新）；该 ID 补充而不替代
自动 identity。

`FilterRule.name` 是 human-readable 名称并保持 cache identity 的一部分；可选
`rule_id`、`version` 和 `content_id` 增加显式语义 identity，修改任一都会选择不同
decision cache。省略时 `rule_id` 默认取 `name`，legacy name-only path 保持兼容。
库不会推断 model、predicate、parse function 或预处理 recipe 的语义变化，所以调用方
必须在这些输出可能变化时更新 `version` 或 `content_id`。`rebuild=True` 在同一声明
identity 下强制新 generation。

filter operation identity 由完整 universe version 和 rule identity 决定，不包含上游
rule generation、selected labels、selection 顺序或返回长度。同一 universe 上不同
selection 可复用同一份 decision cache；一对一 transform 后按稳定 `sample_id` rebase
decision。

增量 `DecisionView` 另外维护 schema v1 的 append-only decision catalog。catalog 只记录
连续 source segment 前缀、每个 label 的 count 和对应的精确 immutable generation；
`open()` / `status()` 一次读取 catalog 即得到 watermark，不再对每个历史 segment 重做
generation readiness 检查。旧的 per-segment cache 不会被静默解释成新 catalog；下一次
`produce()` 会显式扫描连续 ready generations、回填 v1 catalog，然后至多生成下一个真正
缺失的 window。其他 catalog schema version 直接拒绝，需显式迁移。

每个完成的 cache 作为不可变 generation 发布。writer 先原子 rename 完成的 generation
到 `generations/`，再原子替换 `current.json`。reader 解析一次该指针并暴露解析后的
generation 为 `FilteredDataset.cache_path`，即使另一个调用发布新 generation，metrics
和 partition 读取仍停留在同一 generation。每个 live filtered cache 和导出的
`dataset_factory` 在 generation 的 `.lease` 文件上持有共享 OS 文件锁。发布和
`cleanup_filter_generations(...)` 取 rule writer lock，只删除能独占锁定的非 current
generation；进程退出由内核释放 lease，不依赖 PID file、heartbeat 或 timeout。

Decision reader 的 `len()` 只使用 catalog label counts；实际索引在访问对应 segment 时才
读取，并由 8-segment LRU 限制内存和文件资源。catalog 引用的 generation 写入
`.retained` 标记，因此普通 generation cleanup 不会删除固定 decision 前缀仍引用的数据；
读取一个 segment 时只短暂持有 lease，不会让 FD 数量随历史 segment 总数增长。

partition index 文件按 `max_shard_samples`（默认 1,000,000）分片，避免大 label 需要
单个超大 parquet 文件。`commit_samples`（默认 100,000）限制每次写入 shard writer 前
的 in-memory label batch。cache 构造使用隐藏 resume fragments，全部样本覆盖后重放进
最终 cache。`write_workers` 默认一个后台 writer，让 predicate 执行与 parquet 写入重叠；
`write_prefetch` 限制待写 job。单 label selection 保留 shard-lazy file index；多 label
用 lazy sorted merge：构造 view 和读 `len()` 不加载 partition shards，indexed access
增量加载并 memoize 需要的 merge prefix。

`metrics=True` 是 cache readiness 的一部分：存在 partition cache 但缺少
`metrics/metrics.json` 时规则重建。

## 一边生成一边读取

过滤的在线模式与[物化](02_materialization.md#一边生成一边读取)使用**同一套读取视图契约**，
提供两个一等公民读取视图：**固定视图**（固定前缀）与**增长视图**（只增不减）。两者共享
同一并发契约：读取端只能看到已提交的 decision fragments，私有未提交尾部对读者永不可见。

### 两种读取视图（与物化对齐）

| 读取视图 | 语义 | 过滤侧 | 物化侧对应 | 适用 |
| --- | --- | --- | --- | --- |
| **固定视图** | 打开时刻固定前缀，长度不变；重开/重载见新提交 | `DecisionView.open()` | `ViewMaterializer.open()` | 标准训练（epoch 边界刷新）、需要稳定长度 |
| **增长视图** | 打开后持续观察提交，长度只增不减；读取端始终看到所有已提交前缀 | `DecisionView.open_live()` | `ViewMaterializer.open_live()` | 持续消费：增量训练、在线评估、监控 |

```text
                过滤 DecisionView             物化 ViewMaterializer
生产            produce()                     produce()
固定读取        open()                       open()
增长读取        open_live()                   open_live()
状态            status()                      status()
标签选择        select()                      —
```

生产侧两侧对称：`produce()` 是唯一生产入口，每个调用原子发布至多下一个缺失窗口。
`open()` 固定已发布前缀；`open_live()` 观察增长，未提交后缀是 unresolved，不是 reject。
`select()` 用不同 terminal label 复用同一批已发布 decisions，默认 label 是 `accept`。

**方法名语义全局统一**：`open()` 在任何类上都表示固定视图（固定前缀），`open_live()`
在任何类上都表示增长视图——不因类而异。过滤侧唯一入口是 `FilterRule.bind()` + 
`DecisionView.open()` / `open_live()`；物化侧唯一入口是 `ViewMaterializer.open()` /
`open_live()`。

### 固定视图：open()

`open()` 读取调用时可见的**最长连续已发布前缀**（= 所有已提交 decision
fragments 的拼接）：

- 已打开的 reader 永不增长；重开才能看到更新的 watermark。
- 未发布后缀是 unresolved，不是 reject。
- 适合“离线预处理生成 decisions + 训练进程每 epoch 固定读前缀”的工作流，与物化侧
  `open()` 的用法一致。

### 增长视图：open_live()

`open_live()` 在每次读取前先刷新来源 segment 前缀，再检查已发布 decision watermark；发现
新增来源 segments 或新 decisions 时只追加、不重放。只有来源已经 sealed 且 decisions 覆盖
全部已提交来源 segments 后，过滤 reader 才 sealed。

- `__len__`：返回**当前已提交长度**，不阻塞；长度随 `produce()` 发布增长。
- `__getitem__(index)`：index 在当前已提交前缀内时直接返回；超出已提交前缀时，发出
  `RuntimeWarning`（说明该位置尚未提交、正在等待），然后阻塞等待直到 watermark 越过该
  index 再返回；可传 `timeout` 时超时抛错。
- `wait_until(count, timeout=None)`：显式等待至少 `count` 个样本已提交，供调用方先
  wait 再进入稳定读取。
- 绑定动态来源时，读取期间新增的来源 segments 在对应 decisions 发布后立即可见；写入端
  私有尾部永不暴露。已提交但尚无 decision 的后缀保持 unresolved，不按 reject 处理。

### 跨物化阶段的动态链式过滤

多套规则各自覆盖所在阶段的完整 universe；上游过滤不裁剪下游 provider 输入，只在最终
读取边界求交。例如翻译质量和 TTS 质量四路独立生产：

```python
translation_quality = translation_rule.bind(
    dataset_factory=translation.open_live,
)

# TTS producer 仍读取未过滤的完整翻译 universe。
speech.produce(
    dataset_factory=translation.open_live,
    provider_factory=tts_provider,
)

# selection_factory 只影响 speech 的读取视图。
speech_quality = speech_rule.bind(
    dataset_factory=lambda: speech.open_live(
        selection_factory=translation_quality.open_live,
    ),
)

translation_quality.produce(device="cuda:0")
speech_quality.produce(device="cuda:1")
final = speech_quality.open_live()
```

`final` 以 speech/TTS 数据为 payload universe，把翻译 decision 按 `sample_id` 增量投影后，
再与 TTS decision 求交。只有 TTS segment 已提交且两套规则都已决策的共同连续前缀可见；
任一规则 reject 即排除，任一规则 unresolved 则停止公开后缀。共同前缀只追加，因此已有
logical index 不会回填或重排。动态投影逐样本校验一对一 append-only `sample_id` 顺序；
换序、缺失或 sealed 后数量不一致会显式报错。

### 生产方与读取方隔离

与[物化](02_materialization.md#生产方与读取方隔离)相同，过滤侧生产方和读取方是两个
独立角色，通过已发布 decision 前缀协调，互不了解对方：

| | 生产方 | 读取方 |
| --- | --- | --- |
| 入口 | `DecisionView.produce()` | `DecisionView.open()` / `open_live()` |
| 需要的参数 | `device`、`batch_size`、`num_workers`、`prefetch_factor`、`write_workers`、`commit_samples`、`max_shard_samples` 等 | **无**（只轮询已发布前缀，不持有 GPU、模型或批量配置） |
| 典型运行环境 | 独立 producer job / 后台进程 | 训练进程 / 评估进程 |

读取入口 `open()`/`open_live()` 不接受任何生产参数——它们只检查已发布 decision
windows。生产参数在 `produce()` 调用显式传入，生产循环由生产方显式控制（可以每轮只
发布一个窗口、按预算停止）；库不提供把生产与读取耦合的自动编排，也不在读取侧暴露
GPU、模型或批量配置。

### RejectReplaceDataset 在线替换

`RejectReplaceDataset` 是 map-style wrapper，在读取时跳过被 reject 的主样本并返回附近
的 accept，或来自 worker-local buffer 的 accept。它是**低拒绝率 CPU 安全网**，不是
缓存 `FilteredDataset` partitions 的替代品：

```python
from anydataset.filter import RejectReplaceDataset

def cheap_cpu_rule(sample):
    return is_finite_waveform(sample) and duration_ok(sample)

train = RejectReplaceDataset(
    accepted_store,  # 通常是 FilteredDataset.select_by("accept")
    cheap_cpu_rule,
    name="tts_safety_v1",
)
```

边界：

- 离线质量规则（GPU ASR、UTMOS、translation models、全语料扫描）留在 `FilterRule` /
  `FilteredDataset`。
- 在线 predicate 必须是对已物化 canonical `Sample` 的廉价 CPU 逻辑；不要挂 CUDA 模型、
  remote providers 或 `RemoteFilterFactory`。
- wrapper 不进入 filter cache identity，不改变 `Spec` 或 store provenance。
- `__len__` 等于被包 dataset；rejects 被替换，不是被丢弃。
- 优先离线 `select_by("accept")`，再用在线规则处理罕见硬失败（空音频、非有限
  waveform、极端时长）。

替换顺序：主 index accept → 顺序探测 `index+1, index+2, ...`（modulo length，最多
`max_probe` 个邻居）→ worker-local accept buffer（至少 `min_buffer` 个时随机返回）→
否则 raise。绝不静默返回被 reject 的样本。每个 DataLoader worker 持有自己的 buffer，
无跨进程共享队列。

拒绝率信号在滑动 `stats_window`（默认 200）上跟踪：

| 信号 | 默认 | 行为 |
| --- | --- | --- |
| `warn_reject_ratio` | `0.05` | 记 warning（带 cooldown） |
| `max_reject_ratio` | `0.20` | raise `RuntimeError` |
| cold start / `max_probe` miss | — | buffer 仍低于 `min_buffer` 时 raise |

频繁的在线 rejects 意味着该规则应进 `FilteredDataset`，而不是更大的 buffer。
默认：`buffer_size=64`、`min_buffer=8`、`update_prob=0.25`、`max_probe=32`、
`warn_cooldown_s=30.0`。

## 质量规则

`anydataset.quality` 下的模块只提供可传给 `FilterRule` 的规则类和 profile 类，不拥有
source、preset、cache root 或训练采样策略。

- `quality.text.TextQuality` 只检查单个文本 item。
- `quality.text.TextAcceptability` 和 `quality.text.ChineseGEC` 是可选模型规则，仍按
  单个 role/text item 输出自己的 label、flags 和指标。
- canonical 文本语言用 `TextMeta.LANG -> Lang` 表达；preset 或 parser 入口用
  `remap_lang(...)` 把数据集原始标签映射成 enum，quality 层不再接收裸字符串。
- `quality.translation.TranslationQuality` 只检查 source/target pair，输出 `accept` 或
  `reject`。
- `quality.rules.QualityChain` 按调用方传入的顺序组合原子规则，并负责 `accept`、
  `review`、`reject` 的链式转移。
- `quality.speech.SpeechQuality` 读取 audio item 和同 role text，输出 `accept` 或
  `reject`，并把阈值命中、缺字段等审计信息放进 `FilterDecision.metrics`。
- `SpeechQuality(codec_provider=provider)` 只读取 `provider.output` 的 frame codes，
  通过 `provider.codec.decode()` 评估 codec 重建音频，不回退原始 waveform。同长度
  codes 在 predicate batch 内合并解码，speech evaluator 仍按原样本顺序逐条执行。

示例：文本质量规则链 + metrics：

```python
from anydataset import (
    AnyDataset,
    FilterRule,
    Lang,
    Preset,
)
from anydataset.quality.rules import QualityChain, Rule
from anydataset.quality.text import TextQuality
from anydataset.quality.translation import TranslationQuality
from anydataset.types import Role

def dataset_factory():
    return AnyDataset.preset("wmt19", source_lang="zh", target_lang="en")


def translation_factory():
    return QualityChain(
        (
            Rule(
                "source_text",
                TextQuality(role=Role.SOURCE, lang=Lang.ZH),
            ),
            Rule(
                "target_text",
                TextQuality(role=Role.TARGET, lang=Lang.EN),
            ),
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

filtered = FilterRule("mt_quality_rules_v1_zh_en", translation_factory).apply(
    dataset_factory=dataset_factory,
    metrics=True,
)
train = filtered.select_by("accept")
```

语音质量示例：

```python
from anydataset import AnyDataset, FilterRule, Source, Spec
from anydataset.quality.speech import SpeechQuality

def speech_dataset_factory():
    return AnyDataset(
        Spec(source=Source.STORE, path="/data/speech-quality-input", split="train")
    )


def speech_factory():
    return SpeechQuality()

filtered = FilterRule("speech_quality_v1", speech_factory).apply(
    dataset_factory=speech_dataset_factory,
    metrics=True,
)
accepted = filtered.select_by("accept")
```

speech quality warning（缺 waveform 或缺同 role text）是 metrics payload 中的审计信号；
非有限 waveform 在执行 evaluator 前硬拒绝。接入神经网络评估器时，模型路径、阈值和
版本应体现在 `FilterRule.rule_id`、`FilterRule.version` 或调用方配置里；filter cache
不会自动推断这些语义变化。详细阈值语义见
[`../speech_quality.md`](../speech_quality.md) 和
[`../translation_quality.md`](../translation_quality.md)。

## 多设备与进程

`device="auto"` 解析所有可见 CUDA device（CUDA 不可用时解析 CPU）。单 device 在调用
进程内运行；多 device 用 `Runtime.process_start_method`（默认 `"spawn"`）为每个 device
启动固定 worker。传 `device="cpu"` 强制 CPU；传 iterable 如 `("cpu", "cpu")` 或
`("cuda:0", "cuda:1")` 显式并行化 cache 构造。

多设备过滤设置 DDP-style `RANK`、`LOCAL_RANK`、`WORLD_SIZE`、`MASTER_ADDR`、
`MASTER_PORT` 环境变量后再调用 factories，并扫描穷尽 runtime-style index shard 保证
每个 base sample 被覆盖。多设备过滤自己管理这些环境变量；作为离线预处理步骤运行，
不要从已有 DDP 训练进程内部启动。dataset 入口总是 `dataset_factory=...`；默认
`"spawn"` 下 dataset 和 predicate factories 都应是 module-level 可 pickle callable。
`num_workers` 让每个执行进程通过 PyTorch `DataLoader` 读样本；`batch_size` 控制 loader
batch size。

所有有序行和 worker 完成标记收到后，调用方给完成 worker 一个有界宽限期退出；仍停留在
framework/accelerator finalization 的 worker 被终止而不使已完成的 filter 结果失效，
该回退记录在 run log。

## 相关文档

- [模块一：通用 anydataset 定义与 cost-aware dataloader](01_dataset_dataloader.md)
- [模块二：物化](02_materialization.md)
- [Filter cache 细节](../filter_cache.md)——generation、lease、cleanup 契约。
- [Online reject-replace 细节](../online_filter.md)——RejectReplaceDataset 完整语义。
- [Provider 进程服务](../provider_service.md)——远程 filter 执行。
- [性能说明](../performance.md)——多 device filter 扫描与 partition 写入性能。
- [公共 API 边界](../public_api.md)——filter 稳定导入路径。
