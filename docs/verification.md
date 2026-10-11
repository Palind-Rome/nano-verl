# 验证指南

所有训练与模型集成检查均需操作者主动选择。默认 CI 运行静态检查和不启动模型的分支规则、配置、HTTP API 测试。以下命令用于团队自己的验证环境。

## 静态与普通测试

```bash
uv sync --locked --extra cpu --group dev
uv run --no-sync ruff check .
uv run --no-sync ruff format --check .
uv run --no-sync pytest tests/test_branch_policy.py tests/test_config.py tests/test_web.py tests/test_storage.py
```

## 数值与分布式集成

```bash
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 uv run --no-sync pytest -m integration
```

集成测试使用代码内置 tiny 模型与固定数据，无需下载权重。Ray 需要本机允许进程间 socket 通信，机器应提供至少两个可分配 CPU。测试期间使用独立运行目录。

检查点包括：

- 分组优势在样本重排后保持相同，零方差组没有 NaN。
- 全局 token 均值与 DDP 的 rank 平均吻合，padding 对损失无贡献。
- 固定 batch 单/双 rank 的 loss、梯度范数、参数和 Adam 一阶/二阶矩对照。
- 保存后重新建组，恢复 RNG 和 optimizer，下一次采样与更新保持一致。
- worker 丢失、超时和损坏检查点产生可诊断错误，不能报告成功。

## 用户提供的语言模型与 GPU

先按 README 准备本地模型，修改 `configs/hf-cuda.yaml` 并选择设备，固定模型版本、随机种子、全局 batch、采样温度及长度。至少记录 10 步训练的样本、奖励、优势、策略版本和每个 rank 的 token 数。

性能对照先预热，再重复同一配置至少 3 次，分别记录生成、更新、同步等待、总时长、峰值显存和有效 token 吞吐。比较 world_size 时保持全局工作量一致。不要把奖励或参数改变当作泛化能力提升。

## 失败场景

在隔离实验目录中停止一个计算 worker，观察整个任务如何进入失败状态。通过 CLI 恢复，核对读取的完整 step、游标和策略版本。验证损坏检查点应使用副本，避免破坏唯一实验结果。

## 记录模板

| 项目 | 内容 |
| --- | --- |
| 代码提交与依赖锁 | commit、uv.lock 哈希 |
| 设备与系统 | CPU/GPU、驱动、操作系统 |
| 模型与数据 | 本地版本/哈希、数据集划分 |
| 配置 | world_size、seed、batch、长度、temperature |
| 正确性 | 对照对象、容差、最大差异 |
| 故障行为 | 触发方法、状态、恢复 step |
| 性能 | 预热、重复次数、阶段耗时与吞吐 |
| 人工分析 | 观察、原因、后续设计决策 |
