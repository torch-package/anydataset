# anydataset Agents

## 默认约定

- 开始前先阅读父级默认约定：优先读取 `../AGENTS.md`；如果不存在，再读取 `../../AGENTS.md`。本文件只记录本仓库的补充约定。

## 架构边界

- `Spec` 只描述物理数据源：source、path、split、version 和 load options。
- `Source` 只负责 prepare 和 raw row iteration，不在底层猜测任务或字段名。
- `Preset` 负责把内置数据集映射到具体 `Spec`，并通过 `parse_fn` 把 raw row 转成 canonical `Sample`。
- `Sample` 统一使用 `Mapping[tuple[Role, Modality], Item]`，不要恢复旧的 wrapper / `.data` 结构。
- `AnyDataset` 表示 map-style 数据集；`IterableAnyDataset` 表示 iterable 数据集。
  内置 preset 默认保持 map-style；需要流式读取时使用其显式 typed streaming 入口。
- store 的公开入口是 `DatasetWriter`，view / modality / complete-sample 三类
  `Materialized*Binding`、`MaterializedViewAccess`、provider 类型，
  `MaterializationStatus`，`MetadataBinding` / `MetadataDataset` / `MetadataStatus`
  元信息扩展入口，migration / integrity / retained-file maintenance facade
  和 `Source.STORE`。part、fragment、manifest、
  payload 读写与 commit helper 都是内部实现。
- `dataset.morphology` 提供跨下游复用的 audio 样本形态契约：`audio` / `speech` /
  `speech_grid` 的 batch、utterance collate 和 grid view。它不持有 Lightning
  DataModule、Hydra、LBA 或 teacher 训练附件；那些留在 anycodec / speech-to-speech。
  `speech` 强制 waveform + text，speaker 仅为可选 meta；speaker 对照轴属于
  `speech_grid`。`SpeechGridBatch` 为 `[B, S, Text, C, time]`，轴标签是
  `tuple[tuple[str | None, ...], ...]`（每 sample 独立；`None` 表示未知但保留
  轴对应）；**不**默认 flatten，也不从 Speech batch 事后聚合。

## 开发约定

- 新增内置数据集时，在 `src/anydataset/presets/` 下增加 preset class，并注册到
  `AnyDataset.preset()`。`IterableAnyDataset` 用于自定义流式 source，以及已有的
  显式 typed streaming 入口（如 `Emilia(...).streaming()`）。
- 具体数据集字段映射写在 preset 的 `parse_fn` 或清晰 helper 里，不写进 source 层。
- 不新增旧式适配器、格式化器、流包装器、规格别名或模态别名。
- 不做静默兼容旧 manifest 结构；格式变更时通过 schema version 和显式迁移处理。
- PyTorch `DataLoader` 的 worker/LBA/Lightning 装配由调用方显式配置；形态 collate
 （`audio_collate` / `speech_collate` / `speech_grid_collate` / `SpeechGridView`）
 属于可选公开契约，不为缺失 speaker/text 静默补默认值。
- 大数据集默认不要开 Hugging Face `streaming`；`Source.HF` 只在调用方显式传入
  `streaming=True` 时启用，并通过可重放的原生分片接口读取。不因数据集大小自动
  切换模式。需要本地可索引数据时用 `Source.HF_DISK`；scoped prepare 只支持 map-style。
- preset 只声明物理 `Source`，不得为上游下载硬编码 `cache_dir`。`Source.HF` 将
  Hugging Face datasets cache 绑定到当前物理 `Spec` 的
  `$ANYDATASET_HOME/cache/sources/<spec-id>`，从而让 source cache 可以完整复用，且
  不把不同 dataset 的下载混入同一个全局目录。`Source.HF_FILES` 遵循
  `HF_HUB_CACHE`，其次是 `HF_HOME/hub`。`HF_DATASETS_CACHE` 仍供直接调用
  Hugging Face 的代码使用，不改变 AnyDataset source identity。

## 多 worker 和多卡

- source 如果原生支持 sharding，优先使用 source 原生 shard；否则用 index modulo 作为保底。
- source prepare cache path 只由物理 `Spec` 决定，不能因为 task、schema 或 sample metadata 不同而分裂。
- filter cache path 由 dataset identity 和 `FilterRule.name` 决定；物理 dataset 使用 class、`Spec` 和 store provenance，业务管理的输入用显式 `input_id` 版本化。
- `RejectReplaceDataset` 只做低拒绝率的在线 CPU 安全网，不进入 filter cache identity；
  主力质量筛选使用 `FilterRule.bind()` / `DecisionView`，阻塞便捷入口
  `FilterRule.apply()` 返回 `SelectionView`。
