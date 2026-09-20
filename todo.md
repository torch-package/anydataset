# TODO

只记录尚未完成的生产闭环。实验和性能验证继续放在
`docs/experiments/todo.md`。

## Dataset metadata

- Add source/preset-specific canonical metadata projections where physical
  columns already contain reusable facts. Keep source identity independent of
  task semantics and avoid any payload fallback.
- Implement explicit metadata-generation retention/reclamation under reader
  leases; recovery currently preserves prior roots conservatively. Variable-
  length metadata buffers are not part of the fixed-width implementation.
- Shared filesystem, representative workloads and end-to-end training validation
  remain in [experiment TODO](docs/experiments/todo.md).

## Grouped metadata selection

- 在至少一个真实生产流程出现跨数据集复用需求后，再定义 grouped metadata
  selection。当前没有实现或第二个复用场景，不提前增加公共数据契约。

## Reusable reader sessions

- 可选 ReaderSession 已提供 generation detach/close 确认；目标 GPU 吞吐、同步 pinning
  开销、长跑 IPC 资源界限及跨节点/DDP fencing 尚未验收，不作为默认 loader。
  公共边界见 [reader-session](docs/reader-session.md)，具体 AnyCodec 性能对照由消费者持有。
