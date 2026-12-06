# 运行与恢复

CLI 与 HTTP 共用 `Application`。启动命令完成配置、全部数据行、模型/分词器、指纹和本机资源检查后，返回 Run、Attempt 与主控 PID。训练在独立进程继续，关闭浏览器或结束 CLI 查询不等于停止训练。

## 一次 Attempt

1. 应用层在运行根目录命令锁内检查活动任务与未清理占用，写入新的 Attempt 和启动描述。
2. 主控等待 PID/启动时刻确认，然后启动独立 Supervisor 并绑定记录。私有 RayHost 在资源登记后启动 Ray；主控退出不撤销监督能力。共享本机 Ray 只清理登记的 Actor 和 placement group。
3. WorkerGroup 逐一登记已创建 Actor，初始化时并发调用所有 Rank。每个 Worker 检查相同模型、分词器、训练配置和代码摘要，建立 DDP 进程组。
4. Step s 用版本 s−1 采样。主控校验全部样本和完整逻辑组，计算奖励/优势并分发更新；收齐不同 Rank 的匹配 ACK 后，先持久准备样本/指标，再持久提交 Step，最后推进主控版本。
5. 首次初始化保存 C0；在设定间隔及结束时保存所有 Rank 的模型、优化器、Python/NumPy/Torch/CUDA RNG 与数据游标。清单最后发布。
6. 正常完成或停止先进入 finishing。Supervisor 确认注册进程退出、写入 Attempt 终态和清理结果，才删除占用标记。失败或无法核实身份会保留占用，阻止后续启动。

进程生命周期、记录、文件发布分别由 Supervisor、RecordStore、CheckpointStore 负责。主控不自动重试有副作用的更新，也不通过删除旧数据恢复进度。

## CLI

```sh
uv run --no-sync nano-verl validate --config configs/tiny-cpu.yaml
uv run --no-sync nano-verl train --config configs/tiny-cpu.yaml --output runs --run-id example
uv run --no-sync nano-verl status --run-dir runs/example
uv run --no-sync nano-verl stop --run-dir runs/example
uv run --no-sync nano-verl trace --run-dir runs/example --step 1 --json
uv run --no-sync nano-verl checkpoints --run-dir runs/example
uv run --no-sync nano-verl resume --run-dir runs/example --steps 20
# 检查返回的来源、已完成步、可恢复步、重做范围和错误；确认后复制该 token：
uv run --no-sync nano-verl resume --run-dir runs/example --steps 20 --confirm '<confirmation_token>'
```

`train` 与确认后的 `resume` 可加 `--wait` 等待最终清理结果。`resume` 不加 `--confirm` 只检查，不启动。确认时重新校验清单、输入摘要和清理状态；检查后发生变化则拒绝旧 token。目标步数可低于失败 Attempt 已完成步数，但必须超过选中检查点，并明确重做范围。

`trace` 支持 `--kind samples|metrics|events|attempts`、`--attempt current|all|ID`、`--step`、`--group`、`--sample`、`--snapshot`、`--cursor`。默认有效轨迹沿恢复谱系查询；指定旧 Attempt 可查旧记录。

`derive --changes '{"learning_rate":0.0002}' --description '比较学习率' --destination variant.json` 生成配置草稿；基线与检查点保持不变。`train --config variant.json` 才创建新实验。算法变化不允许借助 resume 修改。

旧 schema 只提供状态识别和记录导出，不再进入旧 Trainer/trim_after 路径。旧权重不能被当作新格式自动恢复。

## 真实验证与边界

`tests/test_lifecycle.py` 使用真实本机子进程、Ray Actors、Gloo 和文件，覆盖训练、停止、恢复谱系、旧 ACK、主控退出、部分初始化失败及发布前 ENOSPC 注入。`tests/test_distributed.py` 对固定非零优势批次比较不同 Rank 数的更新，并检验真实序列化后的采样/优化器/RNG 精确重放。故障注入的 ENOSPC 是明确注入点，不声称真的填满了磁盘。

这些 CPU 测试不代表双 GPU/NCCL 验收或真实学习者研究。默认不下载模型，不连接 GPU 服务器。代码指纹覆盖计算/生命周期模块及 Python/数值依赖版本；升级这些代码后不能静默恢复旧检查点，须保留原环境或派生新实验。
