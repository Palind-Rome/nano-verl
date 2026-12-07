# 匿名目标用户测试规程

当前安排：负责人于 2026-12-07 因无法招募参与者，明确要求本轮暂缓真人测试。该项保持未实测，不阻塞本轮 #25/#26 推进；以下规程保留供以后补测。

原研究目标：由至少 10 位非开发目标用户完成首次启动与样本解释。#54 提供规程和汇总工具；尚未执行的真实研究保持 pending。开发成员的练习单独标记 pilot，不计入目标用户样本。

## 统一准备

由 @Palind-Rome 统筹，四人共同招募和执行。只记 P01、P02 等匿名编号，不记录姓名或学号；开始前说明将记录操作耗时和答案，用于课程项目改进。

固定软件提交、锁文件、硬件和说明书版本。安装、依赖、本地模型/数据准备在计时前完成；禁止将环境安装耗时混入“环境就绪后”的 10 分钟。先准备一个来自真实训练的已保存样本，记录 Run/Attempt/Step/组/样本及 snapshot_id，并导出其 CLI JSON 作为主持人的核对依据。

所有受试者收到相同的[控制台说明](console.md)。主持人可以读出任务目标，计时阶段不代替操作或提示答案；帮助、失败和未完成均记录，不能事后删去不成功的试次。需要干预才能完成时在 failure_note 写清楚，不把干预结果算作独立完成。

## 两项任务

1. 环境就绪并宣布开始时计时。用户在本机控制台创建 Tiny CPU 实验，检查配置并启动，直到界面或记录出现第一条已提交 Step。记录 first_step_seconds；未完成为 null 并保留原因。要求至少 90% 用户在 600 秒内达到第一步。
2. 展示指定真实样本，重新计时。要求说明奖励的含义、优势为何为正/负/零、采样和更新 Rank、参与损失的 mask 位置、采样策略版本。根据该快照的实际字段逐项评分，记录 explanation_seconds。每位用户应在 900 秒内正确解释；失败逐人列出。

主持人使用同样的判断标准：奖励与规则相符；优势联系组均值/总体标准差；两个 Rank 的职责分清；mask=1 的回答位置参与损失、问题/padding 不参与；Step s 的采样版本为 s−1。不要要求用户背诵一个与实际数据不一致的示例数值。

## 记录与计算

先创建空白文件，不生成任何虚构受试者：

```sh
uv run --no-sync python -m scripts.acceptance.usability template --commit <实际测试的40位提交SHA> --output .local/study.json
uv run --no-sync python -m scripts.acceptance.usability summarize .local/study.json --output .local/study-summary.json
```

每个 participant 记录具有下列字段（此处是字段说明，不能直接作为实测记录提交）：

- participant_id：唯一匿名编号 P01…；non_developer：是否为非开发目标用户。
- first_step_seconds、explanation_seconds：秒数，未完成用 null，不填 0。
- reward_correct、advantage_correct、ranks_correct、mask_correct、sampling_version_correct：主持人根据真实样本逐项评定的布尔值。
- start_assisted、explanation_assisted：是否接受主持人操作或答案提示；接受帮助的对应任务不算独立完成。
- failure_note：失败、帮助或未完成的原因；失败时必填。
- sample_case：实际样本的 run_id、attempt_id、step_num、group_id、sample_id、snapshot_id。

顶层 source_kind 为 human-observation 或单独的 pilot；facilitator 使用 GitHub 账号。所有目标用户都进入分母，不能排除超时或错误答案。工具检查重复编号、非法数值、缺失原因及样本身份；不足 10 位或 pilot 只能得到 pending。它计算提交记录是否满足规则，不能自动证明记录来自真实人类；来源和评分由主持人签认，并保留原始匿名记录。

未来恢复研究并完成后，另建关联 #25 的补测任务，将汇总、原始匿名记录、测试提交、环境、说明书版本与失败分析提交到 #25。若未达标，建立具体缺陷并保留失败样本；修改后重新测试时使用新记录文件，保留先前结果。没有真实参与者数据时，不产生 passed 的 usability 证据。
