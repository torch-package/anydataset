# Translation Quality Filter

本文档记录文本翻译句对质量过滤的第一版方案。它的目标是用
`anydataset.filter` 已有的分区和 metrics 缓存能力，先跑通低成本闭环；
神经网络模型只作为可选后端进入灰区样本或高价值数据。

## 边界

- 质量判别作用在 canonical `Sample` 上，默认读取
  `(Role.SOURCE, Modality.TEXT)` 和 `(Role.TARGET, Modality.TEXT)` 的
  `TextView.TEXT`。
- `Source` 仍然只负责物理数据读取，不判断任务或字段语义。
- `Preset` 只负责把原始字段映射为 source/target text，不内置质量规则。
- `anydataset.filter` 只负责执行 predicate、缓存 label 分区和 metrics，不承载
  翻译业务规则或神经网络依赖。
- 第一版规则实现放在 `src/anydataset/quality/translation.py`；
  `examples/translation_quality_filter.py` 只保留本地 TSV/CSV 调试入口。

## Label Contract

过滤规则输出三个面向训练选择的 label：

- `accept`：当前规则和已接入模型均未触发排除；适合进入训练候选集，但不表示规则已经证明语义翻译正确。
- `review`：前面规则给出 `reject`，后续规则给出 `accept`，表示规则之间存在分歧；用于人工抽样、LLM 复核或更强模型复核。
- `reject`：当前 pipeline 排除。它可能来自任一原子规则的明确拒绝，或后续模型规则低分。

实现上不需要扩展 `FilterRule`。质量规则直接返回上述字符串 label，filter
缓存会按 label 建分区。

不同训练目标可以选择不同 label：

- 普通机器翻译训练：使用 `accept`。
- 高召回清洗或阈值校准：可抽样查看 `review`，但不要默认并入训练集。
- 质检抽样：重点看 `review`、模型分歧 flag，以及所有 `reject` 的误杀率。
- 严格格式保真任务：仍然从 `accept` 里按 `flags` 排除表面格式变化样本。

## Decision Order

统一规则按优先级决策，而不是把所有指标揉成一个分数：

1. **输入和结构硬错误**：缺失或非字符串文本、空文本、控制字符、过长重复字符、
   明显文字脚本错误、placeholder 或 HTML tag multiset 不一致。这类默认 `reject`。
2. **可判定的数值硬错误**：number parser 能明确解析的数字 multiset 不一致，例如
   `12 -> 13`，默认 `reject`。zh-en 语言对还会先做下文所述的有限跨语言归一化。
3. **表面格式差异**：数值等价但表面形式不同，例如 `6.0 -> 6`，仍输出
   `accept`，并记录 `number_surface_mismatch` flag。
4. **未支持的复杂数字表达**：无法由有限规则证明等价的表达，例如 `兆`、
   written fraction、未配对的月份以及 `early/mid/late`，由 pair 原子规则返回
   `reject`。
5. **结构异常**：长度比例异常或轻度文字脚本偏差由对应原子规则返回 `reject`。
6. **未命中规则**：输出 `accept`，但这只表示轻量规则没有发现问题，不是语义证明。
7. **后续规则**：Bicleaner 等模型规则返回 `accept` 时可以把已有 `reject` 提升到
   `review`；返回 `reject` 时可以把当前 `accept` 或 `review` 降为 `reject`。

典型例子：

```text
12 -> 13                         reject
{price} -> {amount}              reject
6.0 -> 6                         accept + number_surface_mismatch flag
1.9万 -> 19,000                  zh-en accept + number_surface_mismatch flag
19世纪30年代 -> 1830s            zh-en accept + number_surface_mismatch flag
19世纪30年代 -> late 1830s       reject，后续模型 accept 时变成 review
3兆 -> 3 trillion                reject
```

数值比较始终使用 `Counter` multiset 全等：不会忽略任一侧的额外数字，也不会退化成
只比较去重后的 set。因此 `2020, 2020 -> 2020` 仍然是 `reject`。

当 profile 两端恰好是 `Lang.ZH` 和 `Lang.EN` 时，pair 规则自动启用有限的双语数字
等价层。它与 source/target 顺序、dataset 类型以及是否通过 WMT19 preset 构造无关。
当前确认支持：

- 全角数字归一化，并避免 NFKC 把 `¾` 展开为两个普通数字；
- `—`、`–`、`~`、`至` 和 `-` 分隔的范围端点；
- 中文 `万`、`亿`、`万亿`、`万多亿`，以及英文 `thousand`、`million`、
  `billion`、`trillion`，包括 `$70-trillion` 形式；
- `20世纪90年代 <-> 1990s`；
- 中文阿拉伯数字月份与显式英文月份名，例如 `9月 <-> September`；小写 `may`
  和句首情态动词 `May` 不视为月份；
- 全角地名分隔符，例如 `柏林－19年来` 中的 `－` 不视为负号。

这不是通用单位、货币或日期换算器。`兆`、中英文自然语言数字词、written
fractions、温度/货币换算和一侧隐含共享单位的范围仍不放宽；也不比较单位名称的
语义。因此 `12公斤 -> 12 pounds`、`12美元 -> 12 euros` 或 `foo() -> bar()` 仍可能
因为数值一致且其他轻量规则未命中而得到 `accept`。这些约束应由调用方增加专用规则
或交给后端复核，不能从当前 label 反推它们已经一致。

zh-en 中 `$` 后的十进制数字按货币数值处理，不按 shell positional placeholder
处理；braced 和 printf placeholder 仍要求 multiset 一致。其他语言对保留原有
placeholder 和简单数字行为。

## 第一版级联

第一版只做轻量规则和可解释 audit flags：

1. 空文本、控制字符、过长重复字符。
2. 源文和译文长度比例异常。
3. 源文和译文在不同语言时完全相同。
4. 数字 multiset、占位符和 HTML 标签的一致性；zh-en 使用上述有限等价层，未支持
   的复杂数字表达是可恢复 reject。
5. 数字表面形式是否保真，例如 `6.0` 和 `6` 的数值相同，但在训练数据里
   可能应该保留格式差异，默认 `accept` 并写入 `number_surface_mismatch`。
6. 根据语言提示检查主要文字脚本，例如英文应主要是 Latin，中文应主要是 CJK。

这些规则不会证明一句翻译是好翻译，只负责便宜地发现明显脏数据、可直接候选数据和
需要模型或人工复核的灰区。

## Audit Log

`FilterDecision.metrics` 是给人抽样审计看的短日志，不作为完整指标表。第一版每条
样本只写入：

- `source`、`target`
- `decision`
- `source_lang`、`target_lang`
- `flags`

`source_lang`、`target_lang` 在 canonical sample 和 quality profile 中使用
`anydataset.Lang`。外部数据集标签例如 `en_us`、`zh-CN` 必须在 preset、parser
或 CLI 入口用 `anydataset.remap_lang(...)` 显式映射后再进入 quality 规则。

用 `FilterRule.bind(..., metrics=True)` 生成 decisions 后，这些 audit row 会进入内部
filter cache。后续从 `DecisionView.iter_metrics()` 读取 `DecisionRecord` 抽样，也可以按
flags 做人工复核；payload dataset 本身不暴露 metrics。
规则内部用单文本 `quality._text.Metrics` 和文本对 `_Metrics` 分层；具体指标用
`cached_property` 按需计算并在子规则之间共享，但默认不写入日志。
规则层不输出泛化的 `quality_score`。如果接入 Bicleaner 或其他模型，分数应按来源
命名，例如 `bicleaner_score`、`semantic_score` 或 `qe_score`。

## Structured Inspection

需要组合项目 policy 时，不要从 `FilterDecision.metrics["flags"]` 反向推断事实。
`TextInspection` 和 `TranslationInspection` 是冻结、可 pickle 的只读 inspection：

- `TextInspection.from_sample(...)` 暴露 canonical role、原文、空白归一化文本、实际/预期
  `Lang`、valid、字符数、control/replacement 数、script 比例、number、placeholder 和 HTML
  tag counts；counts 是排序后的不可变 `(value, count)` tuple。
- `TranslationInspection.from_sample(...)` 在两端 text inspection 上补 char ratio、normalized
  exact match、pair placeholder/HTML counts，以及方向无关的 zh-en number value counts 和
  unsupported 状态。
- `TextInspection.findings(profile)` 和 `TranslationInspection.findings(profile)` 返回稳定的
  `TextFinding` / `TranslationFinding` enum，不返回带 role 前缀的日志字符串。
- `TextQuality.inspect(sample)` / `TranslationQuality.inspect(sample)` 使用规则已绑定的 role、
  language 和 profile。规则自己的 label、flag 名称和 metrics 仍由原路径生成，因此新增
  inspection 不改变已发布 decision identity。

`replacement_chars` 是事实，不自动增加旧 `TextQuality` flag；是否 final reject、review 或
只做抽样由调用方 policy 明确决定。

## Batched Text Models

`ChineseGEC` 和 `TextAcceptability` 同时实现 scalar `__call__()` 与
`call_batch(samples)`。batch 入口先 inspection 全部样本，仅把 valid 且语言匹配的文本送入一次
Transformers pipeline，再按原 index 恢复 decision；invalid/lang-mismatch 样本不占模型 batch，
也不会改变输出顺序。

生产 binding 应显式固定模型语义参数：

```python
gec = ChineseGEC(
    role=Role.SOURCE,
    revision=GEC_REVISION,
    max_length=256,
    max_new_tokens=256,
    do_sample=False,
    num_beams=1,
    dtype="bfloat16",
    device=device,
)
acceptability = TextAcceptability(
    role=Role.TARGET,
    lang=Lang.EN,
    min_score=0.7,
    revision=COLA_REVISION,
    max_length=256,
    dtype="bfloat16",
    device=device,
)
```

`revision` 会写入对应 item metrics；省略时保留旧 metrics 形状。model、revision、token limits、
generation options 和阈值属于规则语义，调用方必须把它们纳入 `FilterRule.rule_id` /
`version` / `content_id`。device、dtype 和 runtime batch size 是运行参数，不进入 semantic
identity；调用方仍须用 parity/threshold-margin 测试证明不同目标 runtime 不改变发布决策。

## 神经网络后端

神经网络不进入轻量规则默认链。需要时按成本从低到高增加：

1. 单语句子可接受性模型，接入 `TextAcceptability(role, lang)`。英文默认使用
   `textattack/roberta-base-CoLA`；没有默认模型的语种会显式报错，等库内新增
   对应 `Lang -> model` 映射后再启用。使用默认模型前安装 `anydataset[text]`。
2. 中文 GEC 反推质量，接入 `ChineseGEC(role)`。默认使用
   `shibing624/mengzi-t5-base-chinese-correction` 生成纠错后文本，并按
   `gec_edit_count` / `gec_edit_ratio` 判断；它不是 acceptability classifier。
3. 跨语言 embedding 相似度，例如 LaBSE 或 LASER。这个分数只能命名为
   `semantic_score`，表示语义相似，不表示样本适合训练。
4. bitext classifier，例如 Bicleaner AI，分数命名为 `bicleaner_score`。
5. reference-free QE，例如 COMETKiwi。
6. LLM 只用于抽检、阈值校准和 disagreement 样本复核。

推荐只对可恢复 reject、模型分歧样本和每个语种/领域/长度桶的抽样数据使用
神经网络。
如果要在远程 GPU 机器上跑模型，把 Hugging Face 缓存、模型版本、阈值和推理参数
显式写进调用方配置，并把会影响 label 的部分同步写进 `FilterRule.name`。

神经网络分数不能直接把样本升回 `accept`。当前轻量规则优先处理明确配对错误：

- 占位符不同，例如 `{price}` 变成 `{amount}`。
- 可明确解析的简单数值不同，例如 `12` 变成 `13`。
- HTML tag multiset 不同。

一般单位、货币、日期和代码语义不属于当前规则能力，必须由调用方或其他 evaluator
负责。可判定的数值不同默认 `reject`；表面形式不同默认 `accept` 加 flag。链式入口里，
后续规则返回 `accept` 时可以把此前的 `reject` 升成 `review`，但不能直接升回
`accept`；后续规则返回 `reject` 会把当前 `review` 再打回 `reject`。

`Bicleaner` 是 score-to-decision adapter。标量 scorer 仍受支持；实现 `call_batch(source,
target)` 的 scorer 会由 `Bicleaner.call_batch()` 每批调用一次。内置 `BicleanerAIScorer` 延迟
加载 pinned Hugging Face snapshot，校验 `bicleaner-ai` package version、metadata 语言方向、
输出数量/范围，并把 TensorFlow OOM 转成带上下文的 `RuntimeError`。默认由 scorer 按固定的
`model` 和 `revision` 下载 snapshot；调用方已经物化模型时可以传 `model_path`，此时 scorer
只加载该本地目录，不导入 Hugging Face Hub，也不发起下载。`model_path` 是运行时物理位置，
不参与 scorer equality/hash；`model` 和 `revision` 仍定义语义 identity：

```python
scorer = BicleanerAIScorer(
    model=BICLEANER_MODEL,
    revision=BICLEANER_REVISION,
    package_version="3.6",
    source_lang=Lang.EN,
    target_lang=Lang.ZH,
    device=device,
)
bicleaner = Bicleaner(
    scorer,
    source_lang=Lang.ZH,
    target_lang=Lang.EN,
    scorer_source=Role.TARGET,
    scorer_target=Role.SOURCE,
)
```

最后两个 role 参数明确表达 canonical zh-en pair 需要反向送入 en-zh checkpoint；共享层不会
根据语言名称静默交换两端。

## Implementation Shape

`anydataset.quality` 暴露语义类名。单文本、文本对和模型规则都是原子规则，
入口用 `QualityChain` 显式指定执行顺序：

```python
from anydataset import FilterRule, Lang, Preset
from anydataset.quality import (
    Bicleaner,
    ChineseGEC,
    QualityChain,
    Rule,
    TextAcceptability,
    TextQuality,
    TranslationQuality,
)
from anydataset.types import Role

def factory():
    return QualityChain(
        (
            Rule(
                "source_text",
                TextQuality(role=Role.SOURCE, lang=Lang.ZH),
            ),
            Rule(
                "source_zh_gec",
                ChineseGEC(role=Role.SOURCE, max_edit_ratio=0.05),
            ),
            Rule(
                "target_text",
                TextQuality(role=Role.TARGET, lang=Lang.EN),
            ),
            Rule(
                "target_acceptability",
                TextAcceptability(
                    role=Role.TARGET,
                    lang=Lang.EN,
                    min_score=0.7,
                ),
            ),
            Rule(
                "pair",
                TranslationQuality.from_preset(
                    Preset.WMT19,
                    source_lang=Lang.ZH,
                    target_lang=Lang.EN,
                ),
            ),
            Rule(
                "bicleaner",
                Bicleaner.from_preset(
                    Preset.WMT19,
                    source_lang=Lang.ZH,
                    target_lang=Lang.EN,
                    scorer=bicleaner_score,
                    min_score=0.6,
                ),
            ),
        )
    )

rule = FilterRule("mt_quality_rules_v1_wmt19_zh_en", factory)
```

链式组合器负责 label 转移。旧的两参数 `Rule(name, predicate)` 保持原语义：
`accept -> reject` 变成 `reject`，`reject -> accept` 变成 `review`，
`review -> reject` 变成 `reject`。需要区分硬错误和可复核错误时，规则可以静态声明
`reject=RejectDisposition.FINAL`，或按 sample 返回
`QualityOutcome(output, RejectDisposition.FINAL/REVIEWABLE)`；后置规则通过
`review=ReviewAuthority.NONE/ACCEPT/ACCEPT_OR_REVIEW` 声明提升权限。final reject 永不提升，
reviewable reject 最多提升成 `review`，不存在 reject 直接变 accept 的路径。

batch chain 不再把 final row 送给后续 predicate；后续 rule audit row 记录
`{"rule": ..., "skipped": "final"}`。每条已执行规则自己的 label、flags 和
metrics 都会写入最终 audit row 的 `rules` 字段；顶层 `flags` 使用
`rule_name:flag` 形式保留具体来源。Bicleaner 只按 `min_score` 输出
`bicleaner_accept` 或 `bicleaner_reject`。

## Cache Name

`FilterRule.name` 是可读名称，同时为了兼容旧缓存仍参与 identity；建议用 `rule_id` 和
`version` 显式标识会改变 label 或 audit row 语义的规则版本。修改三者中的任一项都会选择
不同缓存。省略新字段时也可以继续把语义版本写进 name，例如：

```text
mt_quality_rules_v1_en_zh_len_0p2_6p0_parser_v1
mt_quality_accept_review_reject_v1_en_zh_parser_v1
mt_quality_bicleaner_v1_wmt19_zh_en_0p6_0p7_rules_v1
mt_quality_cometkiwi_wmt22_v1_en_zh_rules_v1
```

不要依赖库自动检查 predicate、parse function、模型权重或阈值是否变化。

## Example

本地调试可以从 TSV/CSV 文本对开始：

```bash
ANYDATASET_HOME=storage/anydataset-home \
python examples/translation_quality_filter.py \
  --input storage/translation_pairs.tsv \
  --source-column source \
  --target-column target \
  --source-lang zh \
  --target-lang en \
  --rule-name mt_quality_rules_v1_zh_en
```

这个 example 自带一个轻量 map-style 表格 source，只用于本地小样本调试。大规模
数据应优先进入 Hugging Face map-style dataset 或 `anydataset` store，再复用相同
predicate 和 `FilterRule`。
