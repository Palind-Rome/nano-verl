# 检查点发布与恢复预检

`CheckpointStore` 是 schema 2 的独立组件。每个检查点绑定 Run、来源 Attempt、累计 Step、策略版本和 world_size。
每个 Rank 分别保存 model.pt、optimizer.pt、rng.pt 和 state.json；主控保存 cursor.json，并生成包含文件大小与 SHA256 的 manifest.json。

发布在同一文件系统完成：写入隐藏暂存目录 → 校验全组分片与 Rank 元数据 → 同步数据与目录 → 写入并同步临时清单 → 目录更名 → 最后原子更名 manifest.json → 同步目录及父目录。
manifest.json 是发布标记。没有清单的目录、隐藏暂存目录和缺失/损坏分片不能恢复。失败只清理本次调用创建的未发布文件；已经发布但确认丢失的目录保留，重新扫描判定。

检查点 ID 不覆盖旧内容；同 ID、同元数据的重复发布只返回已校验结果。不同 Attempt 可以产生同一步号的不同检查点。
latest.json 只是提示，发现逻辑不依赖它；按发布序号选择最近完整检查点，不能按历史最大步号选择，以免恢复后跳回旧 Attempt。

接口：

- `publish(id, source_attempt_id=..., step_num=..., world_size=..., metadata=..., writer=...)`：writer 为每个 Rank 写完整状态，元数据要求 code/config/data/model/tokenizer 摘要和 data_cursor。
- `open(id)`：重新检查清单、所有分片的大小/摘要、Rank 版本与游标。
- `catalog()`：快速读取发布头，明确标记 integrity_checked=False；适合列表展示，不能据此加载模型。
- `discover()` / `latest()`：重新校验内容并选择有效检查点；模型状态较大时不应在每次页面轮询中执行。
- `preflight(...)`：按字段列出 world_size、代码/配置/模型/分词器/数据不兼容、目标步数和清理状态错误，返回恢复起点与清单指纹。

Controller 必须在用户确认后、持有运行占用锁时重新执行预检，并核对指纹。CheckpointStore 不负责发起训练、确认资源退出或自动替换失败 Worker。
真实 Tensor 的保存与加载由 Worker 完成；文件协议测试使用明确标注的分片样例，不把它们当作训练证据。真实断电持久性及 GPU 恢复需要对应环境的实测。

检查命令：`uv run --no-sync pytest tests/test_checkpoint_store.py -q`。
