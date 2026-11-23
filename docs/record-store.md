# Attempt 历史与快照存储

Issue [#9](https://github.com/Palind-Rome/nano-verl/issues/9) 的独立组件位于 `record_store.py`，追加日志实现位于 `_record_journal.py`。
当前不替换旧 `RunStore` / Trainer 调用链；#15 统一接入后再移除旧裁剪历史路径。旧测试通过不代表新的训练流程已经完成验收。

## 存储决策

采用 JSONL 追加日志保存事实，SQLite 保存可重建的查询索引。这是作业二“追加记录、可重建索引”的具体实现；只使用 Python 标准库，没有新增服务或运行时依赖。

```text
run/
  record-store.json       schema=2、Run 身份、store_id
  record-log/
    00000001.jsonl       追加事件、样本/指标、Step 提交与 Attempt 来源
    00000002.jsonl       前段存在未完成尾行时，后续写入使用新段
  record-index.sqlite3  可删除、可从日志重建的查询缓存
  .record-store.lock    每次记录/索引操作的文件锁
```

SQLite 的事务只负责索引内部一致性。写操作先在未提交的索引事务中验证，再追加日志并 fsync，最后提交索引事务；日志成功、缓存尚未更新时崩溃，下次访问会发现日志指纹变化并重建。
缓存格式有独立 index_version，升级可重建缓存，不修改 schema 2 的原始日志。索引不能作为模型检查点。

## 公开接口

| 接口 | 行为 |
| --- | --- |
| RecordStore.create(path, run_id=...) | 只在空目录创建 schema 2 存储 |
| RecordStore(path) | 打开已有 schema 2，不隐式迁移旧目录 |
| begin_attempt(id, source_checkpoint=..., metadata=...) | 追加唯一 Attempt；恢复绑定来源检查点和来源 Step |
| prepare_step(id, step, samples=..., metrics=...) | 保存待提交样本/指标；不能覆盖同 Attempt/Step |
| commit_step(id, step, evidence=...) | 持久发布本步记录；只允许按序提交，完全相同的重复提交返回原快照 |
| append_event(id, event, step_num=..., details=...) | 追加诊断；历史 Attempt 结束后仍可记录迟到消息 |
| finish_attempt(id, state, reason=...) | 追加终态；失败须有原因，未提交 Step 不能作为正常完成/停止 |
| snapshot() | 返回固定日志截点的快照标识 |
| query(...) | 查询当前有效轨迹、指定 Attempt 或全部历史，返回分页与缺失原因 |
| iter_snapshot(snapshot_id) | 遍历固定截点内全部原始事件载荷，供 #21 导出 |
| rebuild_index() | 从日志显式重建缓存，保留日志字节 |

记录层 Attempt 的 `open` 只表示尚未记录终态，不能替代 Controller 的 Queued/Running 状态。
短期文件锁只保护存储写入，不替代 Run 独占锁、Supervisor 资源登记或清理确认。
`current`、`all` 保留为查询选择器，不能用作 Attempt ID。

## 提交与恢复

prepare_step 返回成功只说明数据已记录；没有 step_committed 事件时，样本和指标不进入已提交查询结果。
commit_step 的 evidence 可保存 #8 的提交记录；存在 token 时会复核 Run/Attempt/Step/采样版本身份。全组 ACK 的完整判定由 #8 的协议负责，存储层不重新执行训练计算。
一旦写入异常，异常会保留并向调用者传播。调用者应终止当前 Attempt；不能把未知写入结果当成成功，也不能通过自动重试推进训练。

从 A0/C5 恢复 A1 时，只继承 A0 有效轨迹的 1–5 步；A1/6 提交后，默认曲线采用 A1/6。A0/6、未提交的片段和失败事件继续保留。
多次恢复沿来源谱系继承；同一个 checkpoint_id 不能在后续引用中改变来源 Attempt 或 Step。
CheckpointRef 只验证引用对应已提交的轨迹，不检查权重文件、配置兼容性或资源清理。调用 begin_attempt 前，#14/#15 必须完成实际 UC10、确认恢复和资源清理检查。

## 查询与固定快照

```python
snapshot = store.snapshot()
page = store.query("samples", snapshot_id=snapshot, limit=100)
while page["next_cursor"]:
    page = store.query("samples", cursor=page["next_cursor"], limit=100)

old = store.query(attempt="A0", step_num=6)
events = store.query("events", attempt="all")
```

示例假定已有 store，展示存储 API，不表示已有真实模型训练结果。

- `attempt="current"`：在快照截点选择最新 Attempt，合并其继承轨迹与自身成功提交。
- 指定 Attempt：只取该 Attempt 自己产生的记录；继承的 Step 返回 `step_inherited`，可用 current 视图或原始 Attempt 查询。
- `attempt="all"`：包括各次 Attempt 的已提交记录。样本/指标逐条标记 `current` 或 `historical`，不会删除回滚历史。
- `kind` 支持 samples、metrics、events、attempts。events 包含生命周期和诊断；prepare 事件摘要不重复携带大批样本数据，完整载荷保留在原始日志中。
- 快照固定的是记录截点和当时的有效谱系。恢复、后续写入和索引重建均不改变已有快照的记录集合。
- 分页须保持原查询条件，传回 next_cursor；游标绑定快照及查询条件，不允许拿到另一个 Run 或过滤条件下使用。
- limit 为 1–1000；缺失原因区分 no_attempt、attempt_not_found、step_uncommitted、step_not_recorded、step_inherited、record_not_found。

`validity` 描述轨迹归属，不证明 Token 级字段完整。采样字段完整性及 missing_fields 由 #12/#18 的契约处理。
warnings 是存储当前检测到的不完整尾行诊断，不作为快照中的训练记录；查询可能写入可丢弃的索引和锁文件，但不改写事实日志。
导出时应同时记录 schema_version、store.run_id、snapshot_id，并流式消费 iter_snapshot。它包括失败/历史及未提交载荷；不能把所有 step_prepared 都当成已提交训练步。

## 中断、损坏与旧格式

每行包含连续序号、前一摘要、载荷和 SHA256。完整行的 JSON、序号、摘要或业务顺序不合法时明确报错，不跳过损坏记录。
没有换行结束的尾行不计为已提交事件；保留原字节并给出告警，后续写入换新段，避免截断旧历史。
丢失或无法读取的 SQLite 缓存会重建。`rebuild_index` 也可手动执行；数据校验失败仍会报错，不以重建掩盖源日志损坏。
旧 schema 1 的 metrics/samples/checkpoints 目录不能作为新存储直接打开或写入。旧 API 暂时保留；迁移必须在独立任务中明确设计，不能使用 trim_after 删除历史。

## 验证边界

真实临时文件测试覆盖 A0/A1 同步号、谱系继承、固定分页、延迟导出、索引丢失/损坏重建、完整记录篡改、权限写入失败、并发追加及子进程中途退出。
未进行 GPU、Ray 训练、真实断电或 100×1000 查询性能验收；这些分别由后续接入和验收任务负责。

实现参考：[Python sqlite3 事务与参数绑定](https://docs.python.org/3.11/library/sqlite3.html)、[SQLite 原子提交说明](https://www.sqlite.org/atomiccommit.html)。
