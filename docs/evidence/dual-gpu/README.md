# 双 GPU 验收（#16）

2026-12-14 在 c2f0a1ef819a7e3018dbb19e78893d29dfd3fc71 执行。两张 RTX 2080 Ti，Python 3.12.3、Torch 2.8.0+cu128、NCCL 2.27.3、Ray 2.59.0。此处 uv.lock 的摘要标识源码配套锁文件，实机沿用了租用镜像的 Torch，未验证锁定的 2.6.0 CUDA 构建。

- [正式记录](evidence.json)保留命令参数和环境，解释器路径简写为 python。
- [脱敏观测](observations.json)含十步指标、完整回执、模型与配置摘要及四组最大误差。设备 UUID 在本地核对互异，仅保留物理卡数。主机名、进程号和 Actor ID 已移除。原始 JSON、Notebook 和截图由团队本地保管。
- AC03 使用 Tiny GRU（隐藏维度 32），内置算术题，每步 4 题、每题 8 次采样、每次 1 Token，数字格式奖励。10 步均有非零梯度和两个不同 Rank 的成功回执。采样版本从 0 到 9，提交版本从 1 到 10，清理成功。这是运行验收，不评价答题能力。
- AC04 使用隐藏维度 8 的单层 Tiny GRU，FP32、相同初始权重与空 AdamW 状态。种子 17、42 各比较有效 Token 数 5/9 和 0/9 两种分片。四组损失、逐元素梯度、参数、优化器状态均满足绝对容差 1e-5 加相对容差 1e-4 乘参考元素绝对值。最大梯度绝对差 3.73e-8。

## 复验

使用干净 Git checkout 和已授权的单机两卡环境。Python 应支持 os.pidfd_open 与 signal.pidfd_send_signal。首次实机训练虽保存第 10 步，但 Python 缺少这两个接口导致清理失败。该轮不算通过。成功轮在专属运行环境补齐 Linux 原生 pidfd 绑定，并在子进程上验证信号发送。仓库生产清理路径未更改。

以下为标准环境复验命令。每次指定新的输出目录。运行器要求恰好两张可见卡。

```sh
uv sync --locked --extra cuda --group dev
export OMP_NUM_THREADS=1 RAY_USAGE_STATS_ENABLED=0 RAY_ENABLE_UV_RUN_RUNTIME_ENV=0
.venv/bin/python -c 'import os,signal; print(os.pidfd_open,signal.pidfd_send_signal)'
.venv/bin/python -m scripts.acceptance.dual --device cuda --output .local/dual-cuda
.venv/bin/python -m nano_verl.evidence .local/dual-cuda/evidence.json
```

CPU 预演在 CPU 环境下使用 --device cpu 和独立输出目录。CPU 结果不替代 AC03。复验时不要上传运行目录、权重或访问凭据。
