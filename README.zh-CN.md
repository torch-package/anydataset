# anydataset

[English](README.md)

`anydataset` 是一个面向 PyTorch 的数据集抽象层，用来把不同来源的数据统一成同一种逻辑样本结构。数据集产出 `Sample` 映射；`Schema` 描述训练需要哪些 role、模态、视图和字段；`collate_fn(schema)` 把样本整理成可以交给 PyTorch `DataLoader` 使用的 `SchemaBatch`。

主流程是：

```text
Spec/Preset -> AnyDataset/IterableAnyDataset -> Sample -> Schema -> collate_fn -> SchemaBatch
```

需要先判断“应该 import 哪个模块、最小调用是什么”时，见
[模块与调用方式](docs/modules.md)；兼容性边界见[公共 API 边界](docs/public_api.md)。

## 安装

```bash
pip install anydataset
```

如果要处理 Hugging Face 数据集或音频文件：

```bash
pip install 'anydataset[huggingface,audio]'
```

本地开发环境：

```bash
pip install -e '.[huggingface,audio,dev]'
```

模型 provider 按需安装。使用 `LongCatProvider` 前安装
`anytrain[longcat]`；使用 `WhisperASRProvider` 或默认语音质量 evaluator 前安装
`anytrain[speech]`；使用 `TextAcceptability` 或 `ChineseGEC` 前安装
`anydataset[text]`；使用
`MossTTSProvider` 前安装 `anytrain[moss-tts]` 和 `anydataset[audio]`。

## 快速开始

使用内置数据集时，`AnyDataset.preset()` 同时提供 source 和 parser。内置 preset 全部是
map-style：`MNIST`、`CIFAR10`、`FSD50K`、`COMMON_VOICE`、`COVOST2`、`CVSS_T`、
`EMILIA`、`FLEURS`、`LIBRISPEECH_ASR`、`LIBRITTS`、`ESC50`、`NSYNTH`、`SEED_TTS`、
`UNIST`、`YODAS` 和 `WMT19`；`IterableAnyDataset` 用于真正流式-only 的自定义 source。
Emilia 还提供显式的 `Emilia(...).streaming()` typed 视图，同时 `Emilia(...)` 保持
map-style。两个构造器都接受 `transforms=...` 做 parse 之后的
item-level 变换。

```python
from anydataset import AnyDataset
from anydataset.types import Modality, Role

dataset = AnyDataset.preset("fleurs", split="validation")
sample = dataset[0]

audio = sample[Role.DEFAULT, Modality.AUDIO]
waveform, sample_rate = audio.waveform()
```

一个完整的快速数据流示例：定义 schema、规划 cost-aware 动态 batch、collate：

```python
from anydataset import AnyDataset, CostContext, CostManifest, ManifestCostSource
from anydataset import anydataset_cost_home
from anydataset.dataset import SchemaBatch, collate_fn
from anydataset.types import AudioReq, AudioView, Modality, Role

dataset = AnyDataset.preset("fleurs", split="train")
# 另行启动 anydataset-cost-producer，使用相同的 manifest 和 context。
manifest = CostManifest(
    anydataset_cost_home() / "fleurs-frames-v1",
    CostContext("frames-v1", universe_id="fleurs-train-revision"),
)
cost_reader = ManifestCostSource(manifest, dataset.sample_id)
dataloader = (
    dataset.loading("cost_aware")
    .costs(cost_reader, max_batch_memory=64_000)
    .batching(shuffle=True)
    .runtime(
        collate_fn=collate_fn(
            {
                (Role.DEFAULT, Modality.AUDIO): AudioReq(
                    views=frozenset({AudioView.WAVEFORM}),
                )
            }
        ),
        num_workers=4,
    )
    .build()
)
batch: SchemaBatch = next(iter(dataloader))
```

应用需要在交给子进程或机器特定路由前，把 `"auto"` 冻结为当前进程可见的具体设备时，
使用 `anydataset.runtime.resolve_devices(...)`。该函数只解析设备名称，不占用设备，也不加载模型。

## POSIX 写入权限

anydataset 自己持有的写入流程统一接受一个权限值：

```python
from anydataset.store import DatasetWriter, WritePermissions

permissions = WritePermissions(file=0o640, directory=0o750)
DatasetWriter(
    "/data/my_anydataset",
    dataset_id="shared-store",
    permissions=permissions,
).write(samples)
```

显式值是流程创建文件或目录时传给创建 syscall 的 requested mode；所有 workflow 文件、
catalog、lineage、source catalog 及其 lock 的 effective mode 都受进程 `umask`、default
ACL 和文件系统语义约束。`permissions=None` 使用各操作的默认 requested mode，同样受普通
机制约束。requested 文件 mode 必须至少包含 owner 读写权限（`0o600`），requested 目录
mode 必须至少包含 owner 读写与 search 权限（`0o700`）。materializer 和 filter 续跑必须
使用创建 staging 状态时相同的 requested 值，但不记录或校验 `umask`；需要
effective mode 保持一致时，调用方应保持 launcher 的 `umask` 稳定。构造 dataset 时另用
`cache_permissions=`，它只覆盖 anydataset 自建的 source metadata、转换后的 Parquet、
store validation、`AudioView.FILE` 解包 cache 及相关锁。

两个参数都不会仅因流程选择该策略而 chmod 既有路径，也不控制 `datasets` /
`huggingface_hub` 自管 cache、自定义 source 或 provider 创建的文件、进程私有 scratch、
runtime logs、ACL、owner、UID 或 GID。完整所有权边界见
[公共 API 边界](docs/public_api.md#posix-write-permissions)。

## 功能文档

先用[模块与调用方式](docs/modules.md)选择入口，再进入下面的专题文档查看完整行为。

功能按三个模块组织，各模块在适用处说明"一边生成一边读取"的语义。

| 模块 | 范围 |
| --- | --- |
| [1. 数据集与 cost-aware dataloader](docs/features/01_dataset_dataloader.md) | 核心数据模型（`Spec`/`Source`/`Preset`/`Sample`/`Schema`/`View`/`Meta`）、`DatasetUniverse` 与 `SelectionView`、source 注册、cost-aware 动态 batch、DDP 规划同步、schema collate。 |
| [2. 物化](docs/features/02_materialization.md) | store 格式与写入、显式权限的 view/sample/modality 物化 binding、speaker 条件、可续跑 fragment 流水线，以及两种对齐读取视图的一边生成一边读取：`open()`（固定快照）与 `open_live()`（增长前缀，警告+等待）。 |
| [3. 过滤](docs/features/03_filtering.md) | predicate 契约、过滤入口（`apply` / `bind`+`produce` 配合 `open()` / `open_live()`）、decision cache identity 与 generation、质量规则，以及与物化对齐的一边生成一边读取和 `RejectReplaceDataset`。 |

其他专题文档：

- [Filter cache 细节](docs/filter_cache.md)——decision cache generation、lease 与清理。
- [在线 reject-replace](docs/online_filter.md)——`RejectReplaceDataset`。
- [Provider 进程服务](docs/provider_service.md)——远端 provider/filter 执行。
- [性能说明](docs/performance.md)——性能边界与 benchmark 入口。
- [日志说明](docs/logging.md)——source/materializer/filter 的 run 日志。
- [三槽位虚拟盘](docs/virtual_disk.md)——两个数据槽位在训练读取与后台下载处理之间轮换，第三个槽位固化 cost 和元数据。
- [质量阈值](docs/speech_quality.md) 与[翻译质量](docs/translation_quality.md)。
- [Python 兼容性](docs/python_compatibility.md)——支持的 Python 版本。

## 开发

```bash
python -m compileall -q src tests examples
python -m ruff check src tests scripts examples
python -m ruff format --check src tests scripts examples
python -m basedpyright --pythonpath "$(python -c 'import sys; print(sys.executable)')"
python scripts/check_type_completeness.py
python -m pytest -q
```

## 发布

破坏性行为替换见 [anydataset 3.0 迁移指南](docs/v3_migration.md)（更早的
API 清理见 [2.0 迁移指南](docs/v2_migration.md)）。包的大版本不会自动改变
canonical store schema 或稳定数据 identity。

```bash
python scripts/check_release.py
```

包会暴露
`anydataset.__version__`，发布检查会先确认它和 `pyproject.toml` 版本一致，
再运行 pytest、Ruff lint/format、BasedPyright 和导出类型完整度 ratchet，然后构建
sdist/wheel、执行 `twine check`，并在隔离虚拟环境里安装 wheel 做 smoke test。
只想检查版本和测试门禁时，可以加 `--skip-build`。
