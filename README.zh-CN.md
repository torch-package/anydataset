# anydataset

[English](README.md)

`anydataset` 是一个面向 PyTorch 的数据集抽象层，用来把不同来源的数据统一成同一种逻辑样本结构。数据集产出 `Sample` 映射；`Schema` 描述训练需要哪些 role、模态、视图和字段；`collate_fn(schema)` 把样本整理成可以交给 PyTorch `DataLoader` 使用的 `Batch`。

主流程是：

```text
Spec/Preset -> AnyDataset/IterableAnyDataset -> Sample -> Schema -> collate_fn -> Batch
```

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
map-style：`MNIST`、`CIFAR10`、`FSD50K`、`COMMON_VOICE`、`FLEURS`、
`LIBRISPEECH_ASR`、`ESC50`、`NSYNTH` 和 `WMT19`；`IterableAnyDataset` 只用于真正
流式-only 的自定义 source。两个构造器都接受 `transforms=...` 做 parse 之后的
item-level 变换。

```python
from anydataset import AnyDataset
from anydataset.types import AudioView, Modality, Role

dataset = AnyDataset.preset("fleurs", split="validation")
sample = dataset[0]

audio = sample[Role.DEFAULT, Modality.AUDIO]
waveform, sample_rate = audio.views[AudioView.WAVEFORM]
```

一个完整的快速数据流示例：定义 schema、规划 cost-aware 动态 batch、collate：

```python
from anydataset import AnyDataset
from anydataset.dataset import collate_fn
from anydataset.types import AudioReq, AudioView, Modality, Role

dataset = AnyDataset.preset("fleurs", split="train")
dataloader = dataset.dataloader(
    costs=lambda row: row["frames"],
    max_batch_memory=64_000,
    shuffle=True,
    collate_fn=collate_fn(
        {
            (Role.DEFAULT, Modality.AUDIO): AudioReq(
                views=frozenset({AudioView.WAVEFORM}),
            )
        }
    ),
    num_workers=4,
)
batch = next(iter(dataloader))
```

## 功能文档

功能按三个模块组织，各模块在适用处说明"一边生成一边读取"的语义。

| 模块 | 范围 |
| --- | --- |
| [1. 数据集与 cost-aware dataloader](docs/features/01_dataset_dataloader.md) | 核心数据模型（`Spec`/`Source`/`Preset`/`Sample`/`Schema`/`View`/`Meta`）、`DatasetUniverse` 与 `SelectionView`、source 注册、cost-aware 动态 batch、DDP 规划同步、schema collate。 |
| [2. 物化](docs/features/02_materialization.md) | store 格式与写入、view 转换物化（`ViewMaterializer`、`SampleMaterializer`）、模态增加物化（`ModalityMaterializer`、speaker 条件）、可续跑 fragment 流水线，以及两种对齐读取视图的一边生成一边读取：`open()`（固定快照）与 `open_live()`（增长前缀，警告+等待）。 |
| [3. 过滤](docs/features/03_filtering.md) | predicate 契约、过滤入口（`apply` / `bind`+`produce` 配合 `open()` / `open_live()`，legacy `FilterRun`）、decision cache identity 与 generation、质量规则，以及与物化对齐的一边生成一边读取和 `RejectReplaceDataset`。 |

其他专题文档：

- [Filter cache 细节](docs/filter_cache.md)——decision cache generation、lease 与清理。
- [在线 reject-replace](docs/online_filter.md)——`RejectReplaceDataset`。
- [Provider 进程服务](docs/provider_service.md)——远端 provider/filter 执行。
- [性能说明](docs/performance.md)——性能边界与 benchmark 入口。
- [日志说明](docs/logging.md)——source/materializer/filter 的 run 日志。
- [质量阈值](docs/speech_quality.md) 与[翻译质量](docs/translation_quality.md)。
- [Python 兼容性](docs/python_compatibility.md)——支持的 Python 版本。

## 开发

```bash
python -m compileall -q src tests examples
python -m ruff check src tests scripts examples
python -m basedpyright --pythonpath "$(python -c 'import sys; print(sys.executable)')"
python scripts/check_type_completeness.py
python -m pytest -q
```

## 发布

```bash
python scripts/check_release.py
```

`anydataset` v1 把 canonical `Sample` 映射、source registry、filter cache
布局、store schema 和 materializer API 作为公开稳定面。包会暴露
`anydataset.__version__`，发布检查会先确认它和 `pyproject.toml` 版本一致，
再运行 pytest、Ruff、BasedPyright 和导出类型完整度 ratchet，然后构建
sdist/wheel、执行 `twine check`，并在隔离虚拟环境里安装 wheel 做 smoke test。
只想检查版本和测试门禁时，可以加 `--skip-build`。
