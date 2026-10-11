# nano-verl

面向学习和小规模实验的同步分布式 GRPO 框架。使用 Ray 管理计算进程，PyTorch DDP 同步梯度，用明确的数据契约连接采样、奖励、组内优势和策略更新。

项目提供 CLI、本地四视图控制台、完整步骤检查点、样本追踪、可选 SwanLab，以及从 `dev` 开发到 `main` 发布的 GitHub 工作流。

## 环境与安装

使用 Linux、Python 3.11 或 3.12，以及 uv。所有依赖由 `uv.lock` 锁定。代码不在导入、安装或打开控制台时下载模型。

```bash
# CPU 环境
uv sync --locked --extra cpu --group dev

# NVIDIA GPU 环境，选择本项目 CUDA 12.4 PyTorch wheel
uv sync --locked --extra cuda --extra swanlab --group dev
```

CPU 与 CUDA 两个 extra 互斥。CUDA 版本需与运行机器驱动兼容，依赖切换只影响当前项目的 `.venv`。不要修改其他人的环境。

## 快速使用

以下命令由操作者主动执行。微型示例是随机初始化的因果 GRU，无需下载权重，执行真实采样与优化。其奖励可能全为零，它用于学习系统流程，不代表预训练语言模型或推理能力结果。

```bash
uv run --no-sync nano-verl validate --config configs/tiny-cpu.yaml
uv run --no-sync nano-verl train --config configs/tiny-cpu.yaml --output runs --run-id lesson-01
uv run --no-sync nano-verl status --run-dir runs/lesson-01
uv run --no-sync nano-verl resume --run-dir runs/lesson-01 --steps 20
uv run --no-sync nano-verl export --run-dir runs/lesson-01 --destination lesson-01.zip
```

`resume --steps 20` 表示累计目标为 20 步，不是再增加 20 步。恢复时模型、优化器、各 rank 随机状态、数据位置以及算法配置必须匹配。已完成实验也可以从最后检查点继续到更大的目标步数。

停止任务可在另一终端运行：

```bash
uv run --no-sync nano-verl stop --run-dir runs/lesson-01
```

停止发生于安全步骤边界。单次 worker 调用受 `timeout_seconds` 限制；进程退出或超时会停止整个 worker 组，从最后一个完整检查点恢复。

## 使用已有语言模型

把 `configs/hf-cuda.yaml` 中 `model.path` 改为你准备好的本地 Hugging Face 格式模型目录，然后主动运行训练。示例保留 `local_files_only: true`，不自动下载模型，也不允许执行模型仓库的远程自定义代码。基础模型和 tokenizer 必须支持标准 causal LM 接口。

```bash
CUDA_VISIBLE_DEVICES=0,1 uv run --no-sync nano-verl train --config configs/hf-cuda.yaml --output runs
```

Ray 为每个 worker 分配一张设备，worker 内使用可见设备 0。当前策略把一个 worker 组放在同一物理节点，控制器和各 worker 需能访问同一个运行目录。多节点、FSDP、vLLM、复杂重分片和异步采样不在这个实现的接口保证内。

## 本地控制台

```bash
uv run --no-sync nano-verl serve --root runs --port 8765
```

打开 <http://127.0.0.1:8765>。四个视图分别提供实验列表、配置与校验、运行指标/样本轨迹、结果/检查点恢复。页面使用实际保存的实验记录，不注入演示曲线。控制台调用同一 CLI，并限制为本机单用户环境。

详见 [控制台说明](docs/console.md)。

## 训练语义

- 默认无 KL 项的 GRPO clipped policy loss，按整个全局批次的有效 response token 数归一化。
- 同一 prompt 的全部回答先计算组内优势，总体标准差 `unbiased=False`，零方差组优势为零。
- 采样与旧/新 log probability 使用相同温度。训练保留实际采样 token，不经文本解码再编码。
- prompt 与 padding 不计入策略损失，生成 EOS 计入 response mask。
- DDP 会平均各 rank 梯度，因此每个局部 loss 乘以 world size，再用全局 token 数归一化。
- `balance: tokens` 保持每个 rank 的样本数相同，按序列长度贪心分配更新负载；采样顺序和 group_id 不改变。
- 同一批次可以通过 `update_epochs` 做多次优化，期间旧 log probability 固定。对该批次完成更新后才发布新策略版本。

详见 [设计说明](docs/design.md) 和 [验证指南](docs/verification.md)。

## 记录与检查点

每个实验独立保存配置、状态、指标、样本及事件记录。样本包含 group_id、sample_id、采样 rank、更新 rank、奖励、优势和策略版本。检查点目录包含每个 rank 的状态与 SHA-256 清单，所有 rank 保存完成后才发布目录及 latest 指针。

导出的 ZIP 包含配置、指标、样本、事件和检查点清单，不包含模型权重。模型与检查点仅从你信任的本地实验加载。默认日志在本地；选择 `logging: swanlab` 需安装 swanlab extra，默认 offline，cloud 模式需操作者明确配置。

## 合作规范

阅读 [CONTRIBUTING.md](CONTRIBUTING.md) 与 [AGENTS.md](AGENTS.md)。

```text
main                 稳定发布
  dev                集成分支
    feat/...         只能从 dev 开出，只能合回 dev
    fix/...          同上
    chore/...        同上
```

```bash
bash scripts/install_hooks.sh
python3 scripts/branch.py start feat/my-change
# 开发与提交后，PR 的 base 必须是 dev
# 发布只允许 dev -> main
```

GitHub 默认 CI 执行静态检查、配置/HTTP/分支规则测试和包构建。数值与分布式集成测试为手动工作流。CD 在 main 上手动创建附带 wheel/sdist 的草稿 Release，不自动部署服务器或上传 PyPI。远端保护的配置方法见 [发布说明](docs/releasing.md)。

## 目录

```text
src/nano_verl/
  config.py          配置与恢复兼容性
  algorithms.py      GRPO 数学语义
  models.py          因果模型、原始 token 采样
  data.py            数据格式与规则奖励
  workers.py         Ray worker / DDP 通信
  trainer.py         同步控制器与实验流程
  storage.py         原子记录与完整检查点
  cli.py             人和控制台共享的操作入口
  web.py, static/    本地 HTTP API 与四视图界面
configs/             CPU、已有 HF 模型示例
scripts/             分支约束与协作工具
.github/workflows/   CI、手动集成与发布
```

## 参考与许可

设计参考 [verl](https://github.com/verl-project/verl)、[HybridFlow 编程指南](https://verl.readthedocs.io/en/latest/hybrid_flow.html) 和 [童雨轩的教程](https://github.com/tongyx361/blogs/blob/main/posts/verl-tutorial/index.qmd)。实现采用独立的最小模块，并依赖 PyTorch、Ray、Transformers 等现有库，不把框架已有思想或 GRPO 算法作为原创成果。

项目源码采用 MIT 许可。模型、数据与第三方依赖分别遵循其自身许可。
