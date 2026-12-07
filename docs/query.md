# 统一追踪查询

Web 与 CLI 调用 `Application.query → TraceQuery → RecordStore.query`，只读持久记录和可重建索引，不导入模型或连接 Ray。训练进程退出后仍能按同一快照读取。

```sh
nano-verl trace --run-dir runs/example --step 6 --group G0000 --sample S000000 --json
nano-verl trace --run-dir runs/example --attempt A0 --step 6 --json
nano-verl trace --run-dir runs/example --attempt A0 --step 7 --include-uncommitted --json
nano-verl trace --run-dir runs/example --kind events --step 6 --request rollout-123 --json
```

HTTP 的 `/api/runs/{run_id}/samples` 使用同名过滤字段（`attempt/step_num/group_id/sample_id/snapshot_id/cursor/limit/include_uncommitted`）。事件查询另接受 `request_id`，用于关联同一请求在各 Rank 上的阶段记录。通用返回值与 CLI JSON 相同。HTTP 另保留 `samples` 数组别名，兼容原页面。metrics/events/attempts 使用对应路径或 CLI `--kind`。

默认 `attempt=current` 仅选择当前有效谱系中的已提交记录。旧 Attempt 的已提交记录可标记 `historical`；从源检查点继承的有效记录仍标记 `current`。如果要分析失败前采集到的数据，必须指定 Attempt 或 all 并显式启用 `include_uncommitted`，返回的这类记录标记 `uncommitted`，提交序号为 null，不能作为已完成训练步骤。不会为缺失概率、奖励或优势填零。

每一页返回 `snapshot_id` 和可选 `next_cursor`。下一页必须沿用相同过滤条件。cursor 同时绑定快照和是否包含未提交数据。训练追加、开始新 Attempt 或重建 SQLite 索引不会改变已有快照的内容。使用 `--snapshot` 可固定截点重新查询。事件按持久日志序号返回，不按不同进程的 `monotonic_ns` 排序。

不存在的 Run 返回错误；未知 Attempt/Step/样本返回空记录和明确 `missing_reason`。页大小必须为 1–1000，Run 必须是根目录直接子目录，拒绝路径穿越和符号链接。日志缺口通过 warnings 报告，不将不完整尾行当作成功记录。

验证：`tests/test_query.py` 覆盖 CLI/HTTP 字段一致、旧历史、失败记录缺失字段、固定快照、分页重建和无训练依赖导入；`tests/test_record_store.py` 保留日志/索引完整性测试。示例 ID 是参数示意，实际值由运行返回。

## 离线归档

`nano-verl export` 先固定记录快照，再写入样本、指标、事件、Attempt、检查点清单和原始日志。检查点清单来自该快照内已记录的发布事件和 Attempt 来源引用，不读取权重文件。归档成员只允许固定文件名，读取时拒绝路径穿越、符号链接和未知成员。

```sh
nano-verl export --run-dir runs/example --destination /tmp/example.zip
nano-verl trace --archive /tmp/example.zip --kind samples --attempt A0 --step 6 --json
nano-verl trace --archive /tmp/example.zip --kind attempts --attempt all --json
nano-verl trace --archive /tmp/example.zip --kind checkpoints --json
```

`trace --archive` 与 `trace --run-dir` 返回相同的分页字段。默认 `attempt=current` 只返回导出时当前有效谱系的已提交记录，旧 Attempt 使用 `--attempt` 指定，失败前采集的记录需要同时指定 `--include-uncommitted`。

验证：`tests/test_export.py` 使用真实 ZIP 文件核对固定截点、历史 A0/6 与 A1/6、检查点清单、未提交诊断和恶意成员拒绝。
