# 整仓评估（2026-09-18）

> Historical record: cost producer/manifest/reader APIs described below have
> been removed. See [dataset metadata and cost functions](dataset_metadata_cost.md)
> for the current contract and migration.

结论：保留现有公共模型和存储格式，按明确边界整理内部实现。Provider 超时、
校验门禁、cost 依赖方向及 selection 能力边界已完成本轮实施；暂不重写整个
dataset/store。

## 后续实施状态

实施更新于 2026-09-19。下方“范围与验证”及后续评估保留为改动前证据，
其中源码行号对应评估时版本；本次实施已完成：

- Provider 在 TCP/Unix socket 上共享一个连接、认证、发送和完整响应的 deadline，
  超时关闭连接，不遗留后台请求线程。增加认证停滞、发送背压、响应/部分帧停滞、
  wire 兼容和超时后重试回归。同步 Python 序列化和系统 DNS 不可被 socket deadline
  中断，使用边界见 [provider 文档](provider_service.md)。
- Cost 的共享存储/identity 原语移到 `_storage`；manifest、reader/producer 和
  source 形成单向依赖。移除占位类、运行时注入、模块属性转发和测试替身缺参数重试；
  reader/producer 使用真实 `CostManifest` 类型，无需另设重复协议。
- 修复 reader 同时接受 producer 和显式 identity 时，在初始化完成前访问
  `self.manifest` 的错误；补充身份匹配和不匹配两条构造回归。
- Planner 迭代统计移到私有 `PlannerTelemetry`，保留 DDP 状态转换和事件语义。
- Selection 通过内部 snapshot、resolved-query、decision-index 能力提供快速路径，
  不再从其他 selection 对象探测 `_index`、`_indices`、`_index_state` 私有存储。
  非阻塞查询只读取缓存或有界扫描，不调用等待发布的入口。
- 全库格式整理完成；类型基线提高到 3321 known、95 ambiguous、253 unknown
  （90.52%，BasedPyright 1.39.9）。
- HF streaming 约定对齐现有实现和测试：默认 map-style，显式 opt-in 才启用 streaming。

本次验证结果：

- 全量测试：2504 passed、1 skipped、342 subtests passed，耗时 290.24 秒。
  唯一跳过项仍要求两张 CUDA 设备；72 条 warning 主要是既有性能提示。
- 全量运行后补充上述 reader 初始化修复，manifest/reuse 专项复验 167 passed，
  包含两条新增回归。修复前两条均复现 AttributeError，修复后分别验证正常构造与
  CostManifestMismatch。专项复验同时修正一条依赖实际阶段耗时排序的测试断言：
  dominant stage 应属于已记录阶段，不能假设 cost_row/publish 一定比 lookup 慢。
- Ruff lint、全库格式检查（345 个文件）、BasedPyright（零错误/警告）、
  类型完整度门禁和 `git diff --check` 均通过。
- 未执行真实 GPU 模型、在线下载、远程 NAS 性能验收或 wheel 安装验证。

2026-09-19 提交前整仓复验：2575 passed、1 skipped、345 subtests passed，
耗时 228.57 秒；Ruff lint、格式检查（349 个文件）和 BasedPyright 均通过。
类型完整度为 3322/3670（90.52%），95 ambiguous、253 unknown。
本轮实现纳入本次提交。此次不重写 DDP 协议、不修改存储格式，
也不开展尚无 benchmark 依据的物理布局调整。

## 范围与验证

- 已提交上一轮重构：`ffa3113`，11 个文件，新增 477 行、删除 829 行。
  提交使用独立的暂存副本验证，334 项测试通过，BasedPyright 无错误。
- 本报告评估的是提交后的**当前工作区**，包含仍未提交的 cost reuse/follow、
  DDP tail、日志和 store reader 改动；不把它们归入 `ffa3113`。
- 清点了 215 个源码文件、约 94,230 行 Python、111 个测试文件；按公共契约、
  模块依赖和复杂执行路径抽查，并运行完整测试。这不是逐行证明，也不是测试覆盖率测量。
- 全量测试：2495 passed、1 skipped、342 subtests passed，耗时 234.31 秒；
  跳过项是 `test_sample_lineage.py` 中需要两张 CUDA 设备的测试。72 条 warning
  主要是测试刻意使用小 fragment/大量 segment 时的性能提示。
- Ruff lint 通过；BasedPyright 为 0 errors / 0 warnings。
- 导出类型完整度检查通过：3318/3667（90.48%），96 ambiguous、253 unknown。
- Ruff format 全库检查失败，19 个文件需要格式化，均不属于上一轮重构的修改范围。
  本次评估不批量修改它们。
- 未执行真实 GPU 模型、在线下载、远程 NAS 性能验收或 wheel 安装验证。

## 优先事项

### 1. Provider 请求超时不覆盖连接握手（已复现，优先修复）

[request](../src/anydataset/provider/_transport.py#L26) 先调用阻塞的
`multiprocessing.connection.Client`，随后 `send()`，最后仅对 `poll(timeout)`
设定等待期限。连接/认证发生在超时检查之前，`recv()` 也不接受剩余 deadline。
[3.0 迁移文档](v3_migration.md#L23) 则描述 `request_timeout` 能限制每次调用。

本地 loopback 实验：服务端接受 TCP 连接后不回复认证握手，客户端设置
`timeout=0.05`；从服务端 accept 成功开始计时，0.501 秒后客户端仍未返回，
由实验父进程终止。实验不依赖模型加载或网络延迟。

实际影响：即使调用方设置 timeout，服务端在握手阶段停滞时仍会阻塞 materializer
或 filter。当前测试通过不能证明整个请求有时限；测试目录未检索到
`request_timeout` 的专门回归。

建议为连接、认证、发送和完整接收定义一个统一 deadline，并明确中断后的连接与
执行资源清理。验收至少覆盖握手停滞、响应停滞、大 payload 背压，以及超时后下一次
调用仍可正常完成。此次只报告问题，不修改 transport。

### 2. Cost 内部依赖仍靠运行时补接（最值得继续重构）

[cost 包初始化](../src/anydataset/dataset/cost/__init__.py#L101) 批量复制多个实现模块的
全局名字，再向 `_core` 注入真实 `CostManifest`，还替换模块的 `__class__` 来转发
monkeypatch。[占位类](../src/anydataset/dataset/cost/_core.py#L113) 用
`__getattr__ -> Any` 接受任意属性，静态检查无法完整验证 reader/producer 对 manifest
的调用契约。

同一区域还有为测试替身省略 `blocking` 参数而重试调用的
[_call_manifest_method](../src/anydataset/dataset/cost/_core.py#L5405)，以及为历史
monkeypatch 保留的调度分支。这些不是已经复现的数据错误，但说明先前的文件拆分
尚未建立单向依赖。

建议顺序：

1. 将 manifest 与 reader/producer 共享的 identity、索引记录和存储辅助逻辑放到
   无上层运行时依赖的内部模块。
2. 为 reader/producer 实际需要的存储能力定义窄的内部协议，再消除占位类和注入。
3. 测试直接在能力拥有者处替换依赖，逐步去掉模块属性转发和替身兼容逻辑。

保持公共导入、pickle 限制、已有文件 schema 和 detached-reader 行为不变。
验收依靠 cost session、lease、reuse、producer process、readiness 和 DDP 回归，
不以“文件变短”作为完成标准。

### 3. 批次执行与观测代码耦合较重（第二阶段）

[_BatchSampler.__iter__](../src/anydataset/dataset/batching.py#L1659) 约 550 行，
同时负责身份构造失败的跨 rank 传播、规划器启动、同步、shortfall 检查、
审计事件、计时聚合和清理。[_ddp](../src/anydataset/dataset/_ddp.py) 则同时承担
epoch/window 两种控制流程及协议诊断。

建议先分离一次迭代的统计/事件记录对象，保持原有控制流；再按 epoch/window 的
真实协议边界整理同步状态机。不要将每个事件或处理步骤拆成一个文件。
验收重点是失败传播、首批延迟、相同批次数、tail 策略和进程退出，不能只比较输出列表。

### 4. Selection 的能力边界不完整（有扩展需求时处理）

[Selection 协议](../src/anydataset/dataset/view.py#L281) 定义 membership/index，
但[快速路径](../src/anydataset/dataset/view.py#L2790) 仍读取 `_index_state`、`_indices`
等私有字段，并根据多个具体类型区分安全的已解析索引和可能触发全量扫描的属性。
filter 的 referenced selection 同时持有 lineage、进度和序列化状态。

这套防全量扫描保护有实际意义，不宜简单删除。建议将“已有、可有界读取的索引”
表达成内部能力协议，再让固定、live、filter-backed selection 各自实现；不要提前
增加新的公共 selection 类型。验收保留大数据禁隐式扫描、稀疏索引、未知 decision、
跨进程恢复和 stable sample_id 投影语义。

### 5. 发布与类型门禁有明确欠账（可小步完成）

- [发布脚本](../scripts/check_release.py#L44) 强制执行 format 检查；本机 19 个文件
  未通过，因此当前工作区不能宣称发布门禁全绿。应单独提交格式整理，避免和语义修改混合。
- [类型完整度基线](../scripts/check_type_completeness.py#L33) 仍是 1953/2412
  （80.97%，459 个不完整符号），而当前已达 90.48%、349 个不完整符号。
  将当前 50 个 known 人为转成 unknown，得到 89.12%/399 个不完整符号，旧门禁仍通过。
  建议在固定 BasedPyright 版本和环境下上调基线，保住已经获得的类型覆盖。

格式失败文件：`scripts/experiment_scoped_yodas.py`；
`dataset/{_planning,abc,audit,batching}.py`、`dataset/cost/_core.py`、
`dataset/source/{huggingface,protocol}.py`、`presets/yodas.py`、
`store/materialize/pack.py`、`store/part/commit.py`、`virtual_disk.py`；
测试中的 `test_audit`、`test_cost_batching`、`test_cost_producer_process`、
`test_materialization_pack`、`test_scoped_yodas_diagnostic`、`test_yodas_empty_audio`、
`test_yodas_preset`。

### 6. HF streaming 的仓库约定与实现冲突（先统一契约）

[AGENTS.md](../AGENTS.md#L37) 要求 `Source.HF` 拒绝 `streaming=True`；
[实现](../src/anydataset/dataset/source/huggingface.py#L88)、
[测试](../tests/test_huggingface_dataset.py#L135) 和
[功能文档](features/01_dataset_dataloader.md#L188) 却明确接受并测试该模式。
这不是模糊的实现细节，两者给出了相反的公开行为。

在下一次 source/preset 修改前统一约定、文档和测试。本次不自行决定移除现有功能，
也不通过修改 AGENTS.md 默许另一个契约。

## 各模块判断

| 模块 | 判断 | 本轮建议 |
| --- | --- | --- |
| types / Spec / Sample | canonical mapping、物理身份和字段结构清楚 | 保留，不恢复 wrapper 或增加别名 |
| sources / presets | prepare 与 parse 的分层清楚，物理 cache identity 已有明确规则 | 统一 streaming 契约；继续隔离具体字段解释 |
| dataset / cost / batching | 执行与兼容机制是维护风险最集中的区域 | 按上述优先级处理依赖和状态机 |
| selection / filter | generation、lease、lineage 和 bounded scan 有实际约束 | 先补内部能力边界，不合并两者职责 |
| store / materialization | immutable segment、显式发布、恢复与完整性边界值得保留 | 大文件按事务/生命周期边界逐步整理，不改物理格式 |
| provider / service | 模型适配按需加载，服务身份与协议有明确边界 | 优先补请求全程 deadline |
| quality / morphology | 阈值规则、批次形态与训练框架分离 | 无整模块重构理由 |
| translation / VirtualDisk | 工作流和缓存轮换有独立职责 | 保留；真实吞吐收益另做 benchmark |
| runtime / I/O | 共享锁、原子写、权限和进程工具提供了复用边界 | 保留；诊断应与执行状态清晰分工 |

目前没有证据支持重写 canonical Sample、引入统一任务推断层、把 tar payload 全部改成
Arrow，或立即重做 Parquet 物理分片。后两项继续遵守现有 benchmark gate。

建议实施顺序：provider deadline 与回归 → 格式/类型基线/契约对齐 → cost 单向依赖 →
batching 观测分离 → 有真实扩展需求时再收敛 selection 能力。
