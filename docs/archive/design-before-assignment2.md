# 作业二之前的实现设计（历史记录）

此文件描述旧实现，冲突处以[作业二基线](../requirements/assignment2-baseline.md)为准。

# 设计说明

## 目标与边界

nano-verl 以同步训练为基本语义。算法、数据契约、分布式执行和实验状态分别实现。模型更新运行在 Ray actor 内，控制器不依赖 Ray 的隐式对象排序，也不把训练成功等同于 loss 有输出。

本实现支持单节点多进程。`WorkerGroup` 使用 `STRICT_PACK` placement group，所有 rank 启动后共同加入 PyTorch process group。rank 0 提供初始化地址，GPU worker 每个申请一张设备。控制器与 worker 使用同一可访问文件系统。

## 组件

```mermaid
flowchart TD
    UI[本地控制台] --> CLI[CLI]
    CLI --> C[Trainer 控制器]
    C --> W[WorkerGroup]
    W --> R0[Ray actor rank 0]
    W --> R1[Ray actor rank 1]
    R0 <--> |DDP 梯度同步| R1
    C --> S[RunStore 记录与检查点]
    C --> A[奖励与全局组内优势]
```

Ray actor 是执行进程，强化学习 actor 是策略模型。Controller 负责顺序，WorkerGroup 负责启动、分发、收集、超时和退出；PyTorch DDP 完成梯度同步。

## 数据契约

每条生成轨迹保留原始 token、attention mask、response mask、采样时旧 log probability，以及 prompt 的 group_id 和唯一 sample_id。`response_mask` 与 causal target 对齐，形状是 `[N,L-1]`。EOS 属于输出，prompt 和 padding 不属于损失。

采样输出先合并为完整 prompt 组，然后计算优势。重排只改变更新 rank，不改变 group_id 和 sample_id。更新前按本地实际最长序列裁剪尾部 padding，所有 rank 每个更新 epoch 都恰好调用一次 backward，避免 collective 次数不一致。

## 算法与归一化

设第 i 个回答奖励为 r_i，其同组均值和总体标准差为 μ_g、σ_g，ε 为小正数。优势 A_i = (r_i − μ_g)/(σ_g + ε)，且作为常量训练目标。所有奖励相同时优势为零。

设 π_old 是采样时策略，π_θ 是当前策略，ρ_it = π_θ(y_it|prefix)/π_old(y_it|prefix)。损失采用 clipped surrogate，裁剪区间为 `[1−clip_ratio, 1+clip_ratio]`，不含 KL 项。采样与概率计算使用同一个 temperature，不启用 top-k/top-p 以避免分布不一致。

设 M 是全局有效 response token 数，W 是 rank 数，每个 rank k 的本地损失为：

L_k = −(W/M) Σ_(i,t 属于 rank k) mask_it · min(ρ_it A_i, clip(ρ_it) A_i)。

DDP 对 rank 梯度取平均，所以 W 因子恢复全局 token 均值。比较单/双 rank 时必须保持全局数据、损失语义及优化器一致。仅比较第一次 Adam 参数更新可能掩盖统一缩放错误，测试还应比较优化器矩和梯度范数。

## 同步与策略版本

版本 v 生成数据，并固定对应旧概率。组内优势计算完成后，所有 rank 使用相同 v 的数据执行 `update_epochs` 次更新。全体完成后才将版本增加为 v+1。下一轮采样使用更新后的模型，不引入独立推理副本或滞后的异步数据。

这一选择牺牲阶段重叠，换来更清晰的版本边界。后续若引入 vLLM/FSDP/异步，需要新增权重传递、状态分片和策略滞后契约，不能只替换函数调用。

## 失败与恢复

```mermaid
stateDiagram-v2
    [*] --> queued
    queued --> running
    running --> stopping: 用户停止或预算耗尽
    stopping --> stopped: 提交完整检查点
    running --> completed: 达到目标步骤
    queued --> failed: 启动失败
    running --> failed: 计算错误或超时
    failed --> queued: 从完整检查点恢复
    stopped --> queued: 恢复
    completed --> queued: 增加目标步数
```

每个运行根目录通过文件锁限制一个训练任务，CLI 与 Web 共用该锁。信号处理只设置停止标志，不在信号回调中进行文件写入。用户停止请求和时间预算在步骤边界检查；单次 worker 调用受 timeout 限制。

一个 rank 失败时整个 worker 组终止，不让剩余 rank 继续发布部分更新。检查点包括每个 rank 的模型、优化器、Python/NumPy/PyTorch/CUDA RNG，控制器的数据游标与配置/数据哈希。所有 rank 写完后生成校验清单，原子重命名目录，再更新 latest 指针。

恢复严格校验清单、配置和数据，保持 world_size 与计算语义一致。若日志已记录到检查点之后，先裁掉那部分 metrics/samples，保留事件日志说明失败与恢复。导出只含记录和清单，模型状态独立保管。

## 权衡

- 数据经控制器汇总便于追踪，也带来序列化与 CPU 内存开销；当前优先清楚的契约。
- DDP 复制完整模型，易于理解且适合能装入单卡的小模型；显存不是大模型分片方案。
- 逐序列生成牺牲吞吐，换取采样和 log-probability 一致的简单实现。
- token 负载分配只是一种可选择策略，不保证实际加速；要结合 padded 计算、通信、模型与长度分布判断。
- 完整检查点冗余保存每个 rank 的模型和优化器；空间换取明确恢复语义，后续可设计共享模型状态的检查点格式。

## 项目范围内的开发代理

开发代理可以辅助编码、文档与测试。系统不会执行模型生成的代码、开放任意工具调用或自动租用资源。需求、接口决策、代码审阅及测试验收由团队负责。
