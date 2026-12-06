# 完整组、Token 追踪与规则接口

`training_data.py` 为同步 Controller 提供独立数据接口：

1. build_step_rows 按固定游标建立预期样本集合，生成 Step 内唯一的 group_id/sample_id，并绑定 Run/Attempt/Step/采样版本。
2. merge_and_score 校验所有 Rank、请求令牌、样本集合、Prompt身份、完整 G 个回答及张量/掩码形状，再执行评分与总体标准差优势计算。
3. assign_updates 按回答数量均分，可选择按序列长度贪心平衡；只改变物理 Rank，保留样本身份和组关系。

P×G 必须能被 W 整除；不要求 G 本身整除 W。缺样本、重复样本、旧 Attempt、错误请求、未知组和 Prompt 篡改均在评分前拒绝。

持久样本采用全序列对齐：token_ids、response_mask、old_logprob 长度均为 L；首位置为 mask=0、old_logprob=null。
内部损失张量仍使用 L−1 个 causal targets。有效回答位置必须有有限旧概率，Prompt/padding 排除，实际生成的 EOS 包含在内。
记录保存实际采样 Token，不通过解码后重新编码重建。组均值/标准差、奖励、优势、两个 Rank、全局/Rank/样本 Token 计数与 W/M 均由训练数据计算得到。
序列化默认每 Step 最多262144个含padding的Token；超出预算或采集失败时，capture_failure_records保留样本身份并明确列出缺失字段，不用零值补齐。失败片段不发布为成功Step。

`rewards.py` 提供本地白名单：numeric_answer（数值正确性）、exact_match（文本精确匹配）、numeric_format（仅数值格式，用于对照教学）。模型输出从不作为代码执行。
`derivation.py` 生成独立配置草稿、baseline_run_id、变更说明和字段差异。多个字段变化会标记 multi_factor；resume 只接受运行控制项，奖励/算法变化须新建 Run。

已通过固定张量的完整组与分配测试，并用本地微型模型的实际采样验证 Token 追踪。完整样本持久化与 Web/CLI 展示在 Controller/查询接入中完成。
