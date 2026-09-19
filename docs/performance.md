# Performance Notes

本文记录 `anydataset` 当前性能优化的讨论范围、实验顺序和阶段一基准。这里先记录
局部 benchmark 结果；真实数据集和目标机器上的最终结论仍应沉淀到实验结果文档。

## 当前边界

- 内部 materialization engine 和 `FilterRule` 都依赖稳定的全局 `sample_index`，用于分片写入、
  resume fragment、filter partition 和后续 standalone store 的覆盖校验。
- 外层 device/provider worker 继续保持 spawn-friendly。provider 可能加载 CUDA 模型，
  不应为了 DataLoader 读取性能把外层进程模型改成 fork。
- 外层扫描 worker、server 和 reader 的 start method 分开配置。
  reader/writer 的 `auto` 始终使用 spawn；即使 provider 由独立 server 持有，也只有调用方
  验证目标平台和设备边界后才显式选择 fork。多线程进程中显式 fork 会被运行时拒绝；
  此时使用 spawn 或 forkserver。显式 reader/writer 配置始终覆盖 `auto`。
  后台 writer 默认使用 thread backend；只有显式使用 process writer backend 时才读取
  `writer_start_method`。
- 过滤和物化生产入口默认用两个 reader worker、每个 worker 预取四批；其他公开默认值
  仍优先保证跨 provider、跨平台的可用性和可恢复性。高吞吐任务应在调用方
  workflow/job wrapper 中继续显式设置 `batch_size`、`num_workers`、`prefetch_factor`、
  `write_workers`、`write_prefetch`、materializer 的 `fragment_samples`、filter 的
  `commit_samples` 或 `num_shards`，并把
  依赖具体数据集、存储和 GPU 的 benchmark 结论留在对应项目文档中。
- 默认用户数据集以 map-style 为主。`StoreDataset`、`SelectionView` 这类默认
  map-style 语义的 materializer/filter 热路径会使用 map-style indexed
  loader；`AnyDataset` 仍优先保留 source-aware `iter_shard` 路径，避免把顺序
  source 退化成随机访问。`tsv` 和 `sharded_csv` prepare 后使用按源文件生成的
  Parquet cache，因此也走 map-style indexed loader。
- iterable source 只有显式实现全局 `iter_shard` 契约时才会走 source-native
  路径；契约要求返回原始全局 `sample_index`，并由入口校验已产出值的稠密 modulo
  序列。默认不启用会消费完整流的 modulo fallback；兼容旧 source 时必须显式传入
  `allow_scan_fallback=True`。Hugging Face `streaming=True` 是显式 opt-in，
  通过 source-native shard 路径执行；默认 map-style 行为不变。
- store 格式保持稳定；reader 侧可以只读 parquet metadata 和轻量 index 列，按 row group
  懒加载 sample/view manifest 的完整行。`preload=True` 仍表示显式加载并校验所有 view
  manifest。

## Cost producer 与分桶边界

预计算 cost 不再触发训练主进程中的排序/候选搜索：显式 cost loader 强制使用
有界 CPU 子进程，冷启动、跨 epoch 复用和计时口径见
[process planning](process_planning.md)。元数据读取线程不做 batch 选择。

这是 cost-aware batching 的运行时约束，独立于具体的 DataLoader worker
配置：

- 每个 DDP rank 只有一个显式的 `CostProducer`，负责整个 rank-local
  local-shard，而不是当前 epoch 的 sampler 子集。producer 持续执行
  `cost_row -> cost_fn -> publish`，即使暂时没有 reader 请求也继续向前；首步
  等待是可接受的，但等待必须有界并可观测。producer 生命周期由训练/工作流
  orchestrator 管理，不随 DataLoader 创建、销毁或 worker 重启而隐式启停。
- `CostManifest` 是跨 epoch、跨 loader 和跨运行复用的 durable per-index cost
  结果。identity 至少包含 `rank_id`、`world_size`、`sharding_version`、数据
  revision、cost/schema/version，以及会改变数值的 model/codec/tokenizer/runtime
  标识；identity 不变时直接复用，变化时必须新建 namespace。epoch、shuffle seed
  和 bucket membership 不进入 cost identity。
- planner/DataLoader 只发送 scope/epoch 声明、批量 pool 请求、精确 consumed indexes 和
  `cancel`/`close`；旧 reader 或能证明连续消费的外部 coordinator 仍可发送 prefix
  watermark。它们不发送
  per-index demand lane，不 request-on-read，
  不在 foreground 执行 `cost_row`/`cost_fn`，也不因 manifest 尚未完整而静默改变
  shuffle、ordered、drop 或 sample membership。
- cost 与 length-bucket 共享 runtime 的 lifecycle、keyed completion、backpressure、
  bounded wait、cancel 和错误传播能力，但保持两个阶段和两个结果契约。bucket
  是在已发布 cost 上做 epoch/seed-dependent keyed read-side join，再排序和做
  memory-budget batching；其 key 至少是
  `(rank_id, epoch, order_id/seed, pool_id, bucket_config_version)`。
  bucket 不重复执行 `cost_row`/`cost_fn`，也不写入 `CostManifest`；未来若需要
  持久化，使用独立的 derived-manifest namespace。
- bucket 与 cost 都保持 rank-local。DDP step count、尾部 drop/pad 和跨 rank shape
  agreement 仍由 orchestrator 负责，不能由 cost producer 或 DataLoader worker
  猜测或隐式修正。

## 运行时验证结论

- 真实 LongCat 请求中，一次 Unix socket `PING` 的中位数是 0.135 ms；persistent
  connection 能省掉的只会更少，不足以抵消新增的 owner、fork、重连和 shutdown 状态。
  `ProviderServer` 保持一请求一连接。
- server-owned provider 配合显式 fork reader 的 materializer 和 filter 路径已在目标
  Linux Python 3.9 环境通过；这项结果不改变跨平台默认值。
- 分布式动态 batch 验证已确认：存在稳定 index 时可使用 metadata-only final flush，
  无 index 时才需要回退到 object gather；anydataset 的当前 dataloader 直接沿用全局
  index 契约，不再新增独立集成层。

环境、命令和完整测量见
[`001_runtime_followups.md`](experiments/results/001_runtime_followups.md)。真实 provider
入口是 `scripts/benchmark_provider_server.py`。

## 已落地

- `anydataset._runtime.parallel.map_style_sample_index_loader` 使用 rank sampler 分发全局 sample index，
  并由 `MapStyleSampleIndexDataset` 返回 `(sample_index, sample)`。
- wrapper 可以在当前进程复用已构造 dataset；spawn 序列化时丢弃该缓存，让 worker 通过
  `dataset_factory` 懒加载重建。
- 内部 materialization engine 和多设备 `FilterRule` 对默认 map-style shard 语义的数据集使用该
  loader；source 显式提供全局 `iter_shard` 的 iterable dataset 继续走 runtime loader。
- dataset 层 `iter_shard` 是 index-preserving 的 dense global modulo 分区。原生加速
  只通过 source 的 `ShardingSource` opt-in，不调用 raw dataset 的 `shard()` 或局部
  分片方法。内建 `hf-disk`、`hf-files`、`store`、`tsv` 和 `sharded_csv` 通过随机访问
  实现该路径。`Source.HF` 在显式 `streaming=True` 时使用 HF 原生 iterable
  shard；Hub 文件树使用 `Source.HF_FILES`。
- reader/writer worker 的 `auto` 始终使用 spawn，避免静默继承 torch/CUDA/provider
  状态。独立 server 拓扑若已验证 fork 安全，可由调用方显式覆盖 start method；
  多线程进程中的显式 fork 会被拒绝。
- `StoreDataset` 打开时不再把 `samples.parquet` 全量转成 Python tuple；`samples` 保留
  sequence 接口，并按 parquet row group 懒加载完整 sample manifest 行。
- `AnyDataset.from_store(..., views=...)` 在顶层选择训练所需 view，pickle/spawn 后仍保留
  该选择。物理 `Spec` 不混入训练 schema；filter identity 单独记录 view 子集，避免不同
  payload 输入错误复用缓存。
- sample/view manifest 的 schema、row count 和 row-group layout 由同一个
  `ParquetFile` 读取；sample index 的全量一致性校验按 store path 和文件 fingerprint
  缓存，后续打开不再重复扫描，同时仍会拒绝打开过程中发生变化的 manifest。
- store view manifest 使用 Parquet row-group min/max statistics 定位候选 group，
  再懒加载并完整校验该组，在已验证的有序行中二分查找；不扫描全量 index 列。
  每次读取仍经过原 reader 的 path/stat fingerprint 检查。仅当返回的是本 index 已完整
  验证的同一个 immutable tuple 时跳过重复校验；文件更换或 decoded cache 淘汰后重新
  解码的 tuple 必须重新校验。validated LRU 按 `max_cached_groups` 有界，命中更新顺序，
  失败不写缓存，pickle/spawn 不携带缓存。不增加文件句柄或改变 manifest 格式、校验规则。
  该优化依赖原有 fingerprint（device/inode/size/mtime_ns/ctime_ns）和不可变行约束，
  不提供跨 manifest 的并发更新事务；更改布局后仍应重新打开 store。
- store sample 和 view manifest 的 row-group LRU 默认各保留 2 个 group；访问模式明显
  打散、且进程内内存允许时，可通过 `read_store_dataset(...,
  max_cached_groups=N)` 或 `AnyDataset.from_store(..., max_cached_groups=N)` 增大该
  容量。该选项只影响进程内读取缓存，不改变 store identity 或 manifest 格式。
- store 的 shuffle 计划按已选择 view 的 payload shard 组合分组，并按真实 canonical
  sample index 与固定 ceil 宽度的 rank 块求交；sidecar bucket 交错时也不会把样本移动到
  其他 rank。每个 rank 仍尽量保留 payload group 边界，只在 rank 块首尾裁剪 group；非
  shuffle 计划同样按固定连续 rank 块读取。group 扫描结果按 sample/view manifest fingerprint
  缓存在 reader 内；manifest 变化会失效，pickle 后不携带进程内缓存。
- `sharded_csv` 保留 CSV 作为事实来源，prepare 阶段以 spawn process pool 并行生成
  每文件 Parquet part；manifest 原子提交并按源文件 size/mtime 增量复用。读取侧缓存
  Parquet row group，预计算每个文件的 row-group stop，并以 LRU 复用已打开的
  `ParquetFile`；动态 batch shuffle 直接按 row group 生成有界 index group，避免 rank 和
  DataLoader worker 重复解析全部 CSV，也不构造全数据集 Python index list。
- cost-aware planner 接受稳定 cost sequence、callable metadata cost 或单位 cost，并以
  bounded lookahead 流式生成 batch；候选删除和 batch cost 更新不再随全量 pending list
  或当前 batch size 重复放大。planner 的 lookahead 只限制 batch 规划内存，不限制
  `CostProducer` 的进度。显式 rank-local producer 连续计算整个 local-shard，
  `CostManifest` 持久化 per-index 结果并可跨 epoch/运行复用；planner 只随机读取已发布
  cost，miss 时执行有界等待，不在 foreground 重复运行 `cost_fn`。批量等待返回同一批
  `index -> cost` 结果，普通 planner 和 length bucket 都直接使用，不再二次逐条查询。当前显式 producer
  按 `publish_batch_size` 聚合已计算 cost（默认 256），每批只执行一次 JSONL flush 和
  SQLite transaction；末尾不足一批仍会提交。等待耗时、stage attribution 和慢 rank
  告警进入独立的持久运行日志。manifest 不完整时保持用户请求的 shuffle/order 语义，
  只等待或显式失败，不自动切换到 ordered warmup。
  batch budget 默认按 cost 求和，
  也可显式按 `count * max(cost)` 约束 padded tensor 的硬上限。单样本超过 budget 时默认
  报错；普通 DataLoader 可通过 `CostBatching(drop_oversized=True)` 选择告警并丢弃，
  materializer 仍要求严格模式。DDP loader 默认使用
  `distributed_plan_sync="window"`；训练 orchestrator 必须在进入 DataLoader 前创建独立
  planner process group 并通过 `planner_process_group` 注入。每次 iterator 开始时会先在
  静止的 default group 上执行一次 planner group 声明握手；各 rank 必须按相同顺序完成该
  preflight，且不能与模型 collective 并发。首个 batch 只等待首个有限 window，后续窗口在
  planner group 上同步，不会把 planner collective 与 default model group 混用。显式
  `"epoch"` 仍可作为保守模式，但会在首个 batch 前完整生成 rank-local
  plans，并发出全量首步延迟警告；window 没有 planner group 时直接报错，绝不静默退化。
  对 `padded_max`，保留的 plans 会在同步后按 padded cost 稳定排序，使相同 cost 分位在跨 rank
  同步执行。
- part/fragment commit 不再常驻保存 `item ref -> sample_index array`；提交时先写
  ordered sample manifest，再按 view 流式扫描 sample manifest 做覆盖校验。
- 大量 part/fragment 的 manifest 使用固定 fan-in 的分层归并，打开的 parquet 文件数不再
  随输入数线性增长。最终发布 `.ready` 前还会核对声明的 sample 行数、view shard tar
  文件，以及 manifest 引用的全部 payload key。
- immutable staging fragment 在首次提交时执行完整 payload 校验，并在 fragment 内写入
  `.payload-validation.json` 证书；后续打开只读取证书，不再遍历 fragment 文件树。证书
  缺失、损坏或版本不支持时才重新校验；需要主动核对 metadata 时使用
  `commit_store_fragments(..., validate_manifests=True)`（或内部维护 helper），主动检查
  payload 内容时使用公开的 `validate_store_payloads`。
  该快速路径依赖 fragment 原子
  发布后不可原地修改。在线 segment 发布还会只传入与目标 sample range 相交的
  fragment，避免每个 segment 重新发现并校验全部 sibling；范围只覆盖 fragment 一部分时
  会 repack，避免最终 shard 保留 manifest 外 payload。完整 immutable fragment 发布则只
  重写 manifest，并 hardlink payload tar/index（跨文件系统或显式权限策略下回退为 copy），
  不再产生一次 payload 读写。
- materialization pack 的默认 `repack` 路径直接合并 manifest 和 raw payload bytes，不再
  反序列化 `Sample` 或 tensor；`payload_mode="reuse"` 可进一步只合并 manifest 并复用
  payload shards。segment pack 通过 `pack-state.json` 复用稳定 prefix，只重写可继续填充的
  tail 与新增 segments；旧 pack 布局没有 sidecar 时仍可读取和再次完整打包。
- `BackgroundWriteSink` 支持 thread 和 process backend；materializer/filter 默认使用
  thread writer，保留 provider/filter 计算和落盘重叠，同时避免把大 write job 通过
  process pipe pickle 传输。
- 每个 materializer rank 的 writer 在 fragment 阶段结束后归并自己的 rank part；各
  rank 通过屏障确认 fragment 写入完成，再按稳定顺序分配包括续跑产物在内的 fragment。
  主进程最终只对 rank part 做 k-way merge、全局覆盖校验和原子发布。
- 新任务的 missing index 使用 `range`；续跑中 missing 较少时只物化 missing tuple，
  completed 较少时使用保存已完成下标的可 pickle lazy complement，避免按样本总数建立
  大型 Python tuple。
- `PayloadCache` 对已打开的 tar shard 做进程内 LRU 缓存，并优先读取每个 shard 的
  `*.tar.index.json` offset sidecar；sidecar 通过 tar fingerprint 和 header 校验后建立
  `payload key -> TarInfo` 映射。缺失、损坏或旧 store 的 sidecar 只允许有界 tar member
  回退扫描；超过 4096 个 member 会快速失败，并要求显式运行
  `rebuild_store_payload_indexes()` 维护 sidecar，避免首次 payload 读取阻塞在整个 shard
  扫描上。小型 legacy shard 仍保持可读。archive 被淘汰或进程退出后随句柄释放；同一路径的
  shard fingerprint 变化时再次访问会关闭旧句柄，避免 store 重建后复用旧 payload。
- manifest reader 使用按 path、fingerprint 和 pid 隔离的 `ParquetFile` LRU；fork 后不继承
  父进程句柄。`StoreDataset.close()` 和 context manager 会显式释放 manifest、payload archive
  与 file lease，析构函数只作为兜底。
- 最终 store 写入 `payload-groups.json`，按实际 shard 组合保存压缩的等差 sample-index
  分组；多 part 的 modulo 索引不会退化为每样本一条 JSON 记录。shuffle 优先读取该
  sidecar，缺失、损坏或 fingerprint 失效时回退逐样本扫描并生成同样的压缩分组，因此旧
  store 无需迁移即可读取；非 shuffle 读取始终保持全局 sample-index 顺序。
- 大型 `payload-groups.json` sidecar 在 shuffle 首批路径按 mmap 逐组读取，避免先把整个
  `groups` 数组解码成 Python 对象；每组边界校验即时执行，checksum、manifest fingerprint
  与全局覆盖校验在迭代结束时完成。需要在产生任何索引前完成严格全量校验时，调用方应
  显式使用 eager payload-group loader。
- `sharded_csv` 的 `iter_shard` 按 Parquet file/row group 顺序读取，只对当前 shard
  过滤全局 sample index；CSV cache fingerprint 额外包含 device、inode 和 ctime，旧记录
  缺少这些字段时自动失效重建。
- materializer 的 pending output 使用 deque，commit 阶段一次构建 `ref -> sample indexes`
  覆盖缓存，后台 writer 用完成队列降低 pending 扫描成本；collate 对 schema 计划预编译，
  变长 tensor 使用一次性 batch/mask 分配。
- integrity 校验提供 `fast`、`normal` 和 `full` 三档；`normal` 起会拒绝非法或重复的 tar
  payload member，默认的 `full` 还会读取全部 manifest 引用的 payload body，并拒绝 manifest
  外的额外 payload member。JSON 和目录原子替换在支持的文件系统上额外同步父目录，便于断电恢复场景。
- materializer resume metadata 在缺少显式 semantic ID 时使用自动 factory 标识；设置
  `input_id` 或 `provider_id` 后，对应 ID 成为权威 factory marker，execution-only factory
  state 可以变化而不破坏续跑。mutable input、模型 checkpoint 或 adapter 语义变化时必须
  更新对应 ID，避免错误复用 fragment。

## 公开默认值与生产调优

超大数据集的 shuffle 规划按有限 group 窗口增量产生，首个 group 不再等待
完整 epoch 的 group 列表构造；小型数据集继续保持既有确定性顺序。

### 报告与告警

运行不会等到结束才暴露性能信息：materializer/filter worker 在处理首个 batch
后立即输出一次 `*_performance_progress`，后续按 5 分钟节流；filter coordinator
的 `filter_progress` 只在 scan/writer 阶段回调跨过节流窗口或运行结束时输出。主 worker
同时把一行摘要打印到 stdout，结构化快照写入 `events.jsonl`。这些都是阶段边界报告，
不是独立定时心跳；阶段本身持续阻塞时不会产生中间事件。快照包含当前
reader/provider/writer 等待时间、占比、吞吐、瓶颈和已触发的告警；最终 `run-summary`
继续提供完整累计报告。

materializer/filter 的性能报告同时记录 `reader_wait_seconds`、
`provider_wait_seconds` 和 `writer_wait_seconds`，并以累计 worker 墙钟时间计算对应的
`*_wait_fraction` 与 `wait_bottleneck`。reader 是 DataLoader 取 batch 的等待，provider
是 provider 调用服务时间，writer 是调用方因反压或 flush 等待落盘的时间；并行 worker
的 service time 会汇总，但不会被误当成串行墙钟时间。任一阶段占观测墙钟时间至少 50%
时，run-summary 会写入 `performance_warnings`，日志也会发出带建议的结构化
`*_performance_warning` 事件。少于 1 秒的短观测不告警。

cost producer 使用同一套结构化事件，把瓶颈归因到 `cost_row`、`cost_fn`、`publish`
或 `schedule`。当前实现为实际执行的 callback/publish 阶段保存 count、total、average 和
last，并通过 cursor/reader 等待状态识别 schedule lag；同时记录当前
cursor/frontier、producer rate、reader wait、精确 consumption coverage 和诊断用 raw
high-water mark。默认 planner 在 batch 交给 DataLoader 时上报精确 indexes；旧式 prefix
watermark 与精确报告按集合并集计算。显式 FIFO
producer 没有 request queue；`queue_depth` 表示等待下一次 durable commit 的已计算 cost 数，
并受 `publish_batch_size` 限制。bucket 派生阶段另外记录 pool-join wait 和 sort time；失败事件带适用的 `rank_id`、
`pool_id` 与 sample index。超时事件带 producer state、published frontier、最后进展阶段
和最后错误，等待到期后显式失败，不改变 shuffle/order、不丢样本，也不在 reader 线程
重算 cost。

当 reported consumption coverage 在配置的观察窗口内持续领先 published frontier、reader 等待
超过阈值，或 producer 吞吐低于 reader 消费速率时，发出带 dominant stage
(`cost_row`、`cost_fn`、`publish` 或 `schedule`) 的 warning，并附带 rank-local rate、
frontier lag 和阶段累计指标。producer 不做 collective；跨 rank 中位数或 outlier 比较由
orchestrator 从带 rank/local-shard identity 的结构化事件汇总。producer 不满足
“快于 DataLoader”的假设时必须保留这些告警和累计指标，不能静默退化为 loader-bound
或 ordered warmup 模式。

公开生产入口为 map-style 数据读取提供两个 reader worker，并把每个 worker 的预取批数
设为 4；调用方仍应根据任务、硬件和存储显式调优其他吞吐参数。启用默认 reader worker
意味着 dataset factory 必须满足所选 reader start method 的进程传递约束。

| 入口 | 当前默认值 | 默认值定位 | 生产调优入口 |
| --- | --- | --- | --- |
| `Runtime()` | reader/writer 的 `auto` 始终解析为 spawn；writer 默认 thread backend | 不让平台或 server 拓扑静默改变进程语义，避免继承设备状态 | 验证目标平台和设备边界后可显式覆盖 reader/writer start method；只有明确需要跨进程写入时才改 writer backend |
| `DatasetWriter` | `num_shards=1`、`num_workers=0`、`prefetch_factor=None`、`max_shard_bytes=None` | 默认串行写，支持任意 iterable，避免默认要求 dataset factory 可 pickle；不猜物理容量上限 | 大数据集显式传 `dataset_factory`，按数据源和存储调 `num_shards`、`num_workers`、`prefetch_factor`、`max_shard_samples` 和 `max_shard_bytes` |
| `FilterRule.apply` / `DecisionView.produce` | `device="auto"`、`batch_size=1`、`num_workers=2`、`prefetch_factor=4`、`commit_samples=100_000`、`write_workers=1` | 用两个 reader worker 和四批预取覆盖常见 map-style 扫描，并用后台 writer 重叠 partition cache 落盘 | predicate 支持 `call_batch` 时显式增大 `batch_size`；CPU decode 或特征读取重时调 `num_workers`/`prefetch_factor`；不可进程传递的 factory 显式使用 `num_workers=0`；落盘慢时调 `write_workers`/`write_prefetch` |
| materialization bindings / `machine_translation` | `batch_size=1`、`num_workers=2`、`prefetch_factor=4`、`fragment_samples=max(batch_size, 1024)`、`write_workers=1`、`max_shard_bytes=None` | 用两个 reader worker 和四批预取向 provider 供数，以有界 checkpoint 内存让 provider 执行与落盘重叠；durable fragment 完成后立即尝试推进在线稠密前缀 | GPU/provider 生产任务在 workflow/job wrapper 中继续按设备、source 和 provider 显式调参；不可进程传递的 factory 显式使用 `num_workers=0` |
| `AnyDataset.from_store(...)` | `views=None`、`max_cached_groups=2` | 默认保留数据集语义，并限制 manifest row-group 常驻内存 | 只需要部分 payload 时显式传 `views=...`；随机访问较多时调大 `max_cached_groups` |

如果某个 workflow 已经有稳定 benchmark，例如固定 A100、固定 provider、固定 store 后端，
应在对应 workspace/job wrapper 文档中记录推荐组合，并由 wrapper 显式传参。
库级文档只记录这些参数如何影响吞吐和可恢复性。

## 阶段一基准

阶段一入口是：

```bash
PYTHONPATH=src python scripts/benchmark_hot_paths.py
```

`scripts/benchmark_hot_paths.py` 覆盖十组热路径：

- `store_commit`: 多 part store 提交成本。
- `reused_staging_commit`: 同一 immutable staging tree 的首次与重复 discovery/finalize
  成本，并记录各 merge/publication 阶段的结构化进度。
- `sharded_csv`: 物理 CSV 分片的 `iter_shard` 读取成本。
- `sharded_csv_lookup`: 同一 Parquet 文件跨多个 row group 随机读取，并报告打开句柄和
  row-group cache 数量。
- `store_reader`: lazy/preload manifest 的 store 打开成本。
- `store_shuffle`: 首次 payload group 扫描与 fingerprint cache 命中的读取计划成本。
- `store_payload_read`: `all_views` 和 `selected_view` 两种模式下逐样本执行 tar 定位、
  payload 读取和 UTF-8 解码的成本，并报告被跳过的未选择 view payload 数量。
- `sample_index_loader`: 当前 runtime iterable loader 和正式 map-style sample-index loader 实现。
- `filter_parallel`: 多 device filter 扫描、partition cache 写入和提交成本。
- `writer_pipeline`: inline、thread、spawn process 和 fork process 后台写入对比。

`reused_staging_commit` 的本地 SSD 数字来自历史实验 003：64 个八样本 fragment、每样本
两个约 4 KiB payload view。该实验测量的是已经废弃的完整文件集 fingerprint cache；其中
重复 commit 比旧实现快 24.0%-24.1%，但 fingerprint 扫描把重复 discovery 从约 20 ms 增加到
约 87 ms，因此 discovery 加 commit 的端到端收益只有 4.9%-5.0%。这些数字不是当前 warm
open 性能结论。当前实现首次提交时在每个 fragment 内写入 v3
`.payload-validation.json`，后续提交只读证书；证书缺失、损坏或版本不支持时才回退完整
payload 校验。cold discovery 是 111 ms、cold finalize 是 480 ms 的旧实现测量，不应外推到
网络文件系统或当前冷启动。修复 hardlink 自失效和范围提交完整性之前的 optimized capture
已失效，不能与最终实现混用；历史环境、逐阶段数据和适用范围见
[`003_reused_staging_publication.md`](experiments/results/003_reused_staging_publication.md)。

`sample_index_loader` 默认候选：

- `runtime`: 当前 `anydataset._runtime.parallel.runtime_sample_index_loader` 路径。
- `map_default`: map-style wrapper + global index sampler；当前等价于显式 spawn。
- `map_spawn`: map-style wrapper + global index sampler，DataLoader 显式使用 spawn。
- `map_fork`: map-style wrapper + global index sampler，DataLoader 显式使用 fork；仅在当前
  Python 支持 fork 时运行。

快速 smoke run：

```bash
PYTHONPATH=src python scripts/benchmark_hot_paths.py \
  --repeats 1 \
  --store-samples 32 \
  --store-payload-bytes 256 \
  --csv-rows-per-file 32 \
  --sample-index-samples 128 \
  --sample-index-num-workers 0
```

对 DataLoader worker 进程模型做对比时，把 `--sample-index-num-workers` 设为正数：

```bash
PYTHONPATH=src python scripts/benchmark_hot_paths.py \
  --repeats 3 \
  --sample-index-samples 20000 \
  --sample-index-batch-size 32 \
  --sample-index-num-workers 2 \
  --sample-index-variants runtime,map_default,map_spawn,map_fork
```

## 判断标准

- 每个候选必须输出相同的 selected sample count 和 index checksum。
- `store_payload_read` 的 `payload_reads` 必须等于样本数乘已选择 view 数；
  `selected_view` 还必须报告非零 `skipped_payload_reads`。该项单独衡量真实 payload
  读取，不能用只执行 `read_store_dataset()` 的 `store_reader` 打开时间替代。
- `sharded_csv_lookup` 必须覆盖至少两个 row group，同时保持一个打开的 Parquet 文件句柄。
- `map_spawn` 必须能通过 spawn worker 重建 dataset，证明 wrapper serialization 不携带
  已构造 dataset cache。
- 如果 `map_default` 或 `map_fork` 只在特定平台快，默认实现仍要保留显式可控的 start
  method，不能把平台差异藏进静默兼容逻辑。
- provider/filter 是否隔离到 server 不改变 reader/writer 的 `auto`：默认始终使用 spawn；
  经过目标平台验证后可显式选择 fork。
