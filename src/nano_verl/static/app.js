"use strict";
const $ = (selector) => document.querySelector(selector);
const states = {
  queued: "准备中",
  running: "运行中",
  stopping: "停止中",
  finishing: "正在保存与清理",
  completed: "已完成",
  stopped: "已停止",
  failed: "失败",
  legacy_read_only: "旧格式 · 只读",
};
const terminal = new Set(["completed", "stopped", "failed"]);
const OFFLINE_NOTICE = "连接中断，页面保留上次记录，训练独立运行。";
let token = "",
  selected = localStorage.getItem("nano-verl-run") || "",
  view = "list",
  polling = false,
  lastMetrics = [],
  runData = null;
let lastSuccess = null,
  lastRecordUpdate = null,
  needsEventRecovery = false,
  wasOffline = false,
  traceSnapshot = null,
  traceCursor = null,
  traceNext = null,
  traceSequence = 0,
  eventCursor = null,
  eventSnapshot = null;
let samplePage = null,
  selectedSample = null,
  resumePlan = null,
  recoveryRevision = 0,
  derived = null,
  commandBusy = false,
  commandBlocker = null;
const pretty = (value) =>
  typeof value === "number" && Number.isFinite(value)
    ? Number(value.toPrecision(6)).toString()
    : "未记录";
const showValue = (value) =>
  value === null || value === undefined ? "未记录" : String(value);
const timeText = (value) => {
  if (!value) return "未记录";
  const date = new Date(typeof value === "number" ? value * 1000 : value);
  return Number.isNaN(date.valueOf()) ? "未记录" : date.toLocaleString();
};
function el(tag, text, cls) {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = String(text);
  if (cls) node.className = cls;
  return node;
}
function row(values) {
  const tr = el("tr");
  for (const value of values) {
    const td = el("td");
    value instanceof Node
      ? td.append(value)
      : (td.textContent = showValue(value));
    tr.append(td);
  }
  return tr;
}
function message(text, error = false) {
  // A failed request may finish after a newer successful response.
  if (text === OFFLINE_NOTICE && !wasOffline) return;
  const notice = $("#notice");
  notice.dataset.kind = text === OFFLINE_NOTICE ? "connection" : "operation";
  notice.textContent = text;
  notice.classList.toggle("error", error);
  notice.hidden = !text;
}
function connection(ok) {
  if (ok) {
    if (wasOffline) needsEventRecovery = true;
    wasOffline = false;
    if ($("#notice").dataset.kind === "connection") message("");
    lastSuccess = new Date();
  } else {
    wasOffline = true;
    commandBlocker = null;
    updateCommandButtons();
  }
  $("#connection").classList.toggle("offline", !ok);
  $("#connection").textContent =
    `${ok ? "已连接本机记录服务" : "连接中断，页面保留上次记录，训练独立运行"} · 最近成功读取：${lastSuccess ? lastSuccess.toLocaleString() : "尚未读取"} · 记录更新时间：${timeText(lastRecordUpdate)}`;
}
async function syncToken() {
  const response = await fetch("/api/csrf");
  if (!response.ok) throw new Error("无法取得本机会话令牌");
  token = (await response.json()).token;
}
async function api(path, options = {}) {
  let response;
  try {
    response = await fetch(path, {
      ...options,
      headers: {
        "Content-Type": "application/json",
        "X-Nano-Verl-Token": token,
        ...options.headers,
      },
    });
  } catch {
    connection(false);
    throw new Error(OFFLINE_NOTICE);
  }
  connection(true);
  const data = await response.json();
  if (!response.ok) {
    if (response.status === 403) {
      token = "";
      await syncToken();
      throw new Error("会话已更新，此次操作未被接受，请重试。");
    }
    throw new Error(
      typeof data.detail === "string"
        ? data.detail
        : JSON.stringify(data.detail),
    );
  }
  return data;
}
const base = () => `/api/runs/${encodeURIComponent(selected)}`;
function updateCommandButtons() {
  const blocked = commandBusy || commandBlocker !== "";
  const status = runData?.status;
  const recoverable =
    status &&
    !status.legacy &&
    terminal.has(status.state) &&
    status.cleanup_status === "succeeded" &&
    $("#checkpoint-choice").options.length > 0;
  $("#launch").disabled = blocked;
  $("#start-derived").disabled = blocked;
  $("#resume").disabled = blocked || !recoverable;
  $("#confirm-resume").disabled = blocked || !recoverable || !resumePlan;
}
async function refreshCommandState() {
  const { blocker } = await api("/api/command-state");
  commandBlocker = blocker || "";
  if (blocker && resumePlan) invalidateRecovery();
  for (const id of ["#launch-blocker", "#recovery-blocker"]) {
    $(id).textContent = blocker ? `启动和恢复暂不可用：${blocker}` : "";
    $(id).hidden = !blocker;
  }
  updateCommandButtons();
}
async function command(path, body) {
  if (commandBusy) throw new Error("上一条命令正在处理");
  commandBusy = true;
  updateCommandButtons();
  try {
    if (!token) await syncToken();
    return await api(path, { method: "POST", body: JSON.stringify(body) });
  } finally {
    commandBusy = false;
    updateCommandButtons();
  }
}
function show(name) {
  view = name;
  for (const panel of document.querySelectorAll(".view"))
    panel.hidden = panel.id !== `view-${name}`;
  for (const tab of document.querySelectorAll("[role=tab]"))
    tab.setAttribute("aria-selected", String(tab.dataset.view === name));
  if (name === "running") requestAnimationFrame(drawCharts);
  refresh().catch((error) => message(error.message, true));
}
function resetTrace() {
  traceSequence += 1; // Discard replies from a previously selected Run/filter.
  traceSnapshot = null;
  traceCursor = null;
  traceNext = null;
  selectedSample = null;
  $("#sample-detail").hidden = true;
  eventCursor = null;
  eventSnapshot = null;
  $("#trace-step").value = "";
  $("#trace-group").value = "";
  $("#trace-sample").value = "";
  $("#trace-request").value = "";
}
function resetTraceData() {
  traceSequence += 1;
  traceSnapshot = null;
  traceCursor = null;
  traceNext = null;
  selectedSample = null;
  $("#sample-detail").hidden = true;
  eventCursor = null;
  eventSnapshot = null;
}
function selectRun(id, destination = "running") {
  selected = id;
  localStorage.setItem("nano-verl-run", id);
  runData = null;
  $("#errors-only").checked = false;
  $("#no-errors").hidden = true;
  $("#diagnosis").hidden = true;
  $("#diagnosis").replaceChildren();
  resetTrace();
  lastMetrics = [];
  samplePage = null;
  for (const selector of [
    "#samples-body",
    "#events-body",
    "#metrics-body",
    "#group-body",
    "#token-body",
    "#attempts-body",
    "#checkpoint-choice",
  ])
    $(selector).replaceChildren();
  for (const selector of [
    "#stop",
    "#resume",
    "#confirm-resume",
    "#trace-next",
    "#events-next",
  ])
    $(selector).disabled = true;
  $("#trace-snapshot").textContent = "等待所选实验的记录";
  $("#trace-count").textContent = "";
  $("#trace-missing").hidden = true;
  $("#reward").textContent = "—";
  for (const label of document.querySelectorAll(".selected-run"))
    label.textContent = id;
  invalidateRecovery();
  derived = null;
  eventCursor = null;
  eventSnapshot = null;
  lastRecordUpdate = null;
  $("#attempt-choice").replaceChildren(new Option("当前有效轨迹", "current"));
  $("#include-uncommitted").checked = false;
  $("#include-uncommitted").disabled = true;
  $("#preflight-panel").hidden = true;
  $("#derive-result").hidden = true;
  message("");
  show(destination);
}
async function listRuns() {
  const data = await api("/api/runs");
  $("#runs-body").replaceChildren();
  $("#empty-list").hidden = data.runs.length > 0;
  $("#runs-table").hidden = !data.runs.length;
  for (const run of data.runs) {
    const button = el("button", "查看", "secondary");
    button.addEventListener("click", () => selectRun(run.run_id));
    const date = run.created_at
      ? new Date(
          typeof run.created_at === "number"
            ? run.created_at * 1000
            : run.created_at,
        ).toLocaleString()
      : "—";
    $("#runs-body").append(
      row([
        el("span", run.run_id, "run-id"),
        el("span", states[run.state] || run.state, `badge ${run.state}`),
        `${run.completed_step ?? run.step ?? 0} / ${run.total_steps ?? "—"}`,
        run.phase,
        date,
        button,
      ]),
    );
  }
}
function configFromForm() {
  const fields = new FormData($("#config-form"));
  const config = {
    model: { kind: fields.get("model_kind") },
    device: fields.get("device"),
    data_path: fields.get("data_path") || null,
    logging: fields.get("logging"),
    detailed_tracing: fields.has("detailed_tracing"),
    reward_rule: fields.get("reward_rule"),
  };
  if (config.model.kind === "hf") config.model.path = fields.get("model_path");
  for (const key of [
    "world_size",
    "steps",
    "prompts_per_step",
    "group_size",
    "max_new_tokens",
    "temperature",
    "learning_rate",
    "clip_ratio",
    "seed",
    "checkpoint_every",
    "timeout_seconds",
    "max_minutes",
  ])
    config[key] = Number(fields.get(key));
  return config;
}
function facts(target, pairs) {
  $(target).replaceChildren();
  for (const [label, value] of pairs)
    $(target).append(el("dt", label), el("dd", showValue(value)));
}
async function detail() {
  if (!selected) return;
  const run = selected,
    url = base();
  const data = await api(url);
  if (run !== selected) return;
  const first = !runData;
  const status = data.status;
  if (runData && runData.status.attempt_id !== status.attempt_id)
    invalidateRecovery();
  runData = data;
  lastRecordUpdate = status.updated_at;
  connection(true);
  if (status.design_fixture)
    message("设计示例 · 合成记录，未执行训练。R1 / A1 / Step 6。");
  for (const label of document.querySelectorAll(".selected-run"))
    label.textContent = run;
  $("#state").textContent = states[status.state] || status.state;
  $("#step").textContent =
    `${status.completed_step ?? 0} / ${status.total_steps ?? "—"}`;
  $("#phase").textContent = status.phase || "—";
  $("#progress").max = status.total_steps || 1;
  $("#progress").value = status.completed_step || 0;
  $("#run-error").textContent = status.failure_stage
    ? `故障阶段：${status.failure_stage} · Rank：${showValue(status.failure_rank)} · ${status.error || ""}`
    : status.error || "";
  $("#run-error").hidden = !$("#run-error").textContent;
  $("#stop").disabled =
    terminal.has(status.state) ||
    status.legacy ||
    status.state === "stopping" ||
    status.state === "finishing";
  const source = status.source_checkpoint;
  const identity = `${status.design_fixture ? "设计示例 · 合成记录，未执行训练 · " : ""}Run ${run} · Attempt ${status.attempt_id || "—"}${source ? ` · 来源 ${source.checkpoint_id} / ${source.attempt_id} / Step ${source.step_num}` : " · 首次启动"}`;
  $("#attempt-context").textContent = identity;
  $("#result-context").textContent = identity;
  $("#cleanup-context").textContent =
    `资源清理：${status.cleanup_status} · 调试事件丢失：主控 ${status.dropped_events ?? 0}，Worker ${(status.worker_dropped_events || []).join(" / ") || "未记录"}`;
  $("#saved-config").textContent = JSON.stringify(data.config, null, 2);
  $("#export").href =
    `${url}/export${traceSnapshot ? "?snapshot_id=" + encodeURIComponent(traceSnapshot) : ""}`;
  $("#export").setAttribute("aria-disabled", "false");
  if (status.legacy) {
    message("旧格式实验仅供导出与查看原始配置，不能恢复训练。");
    $("#resume").disabled = true;
    return;
  }
  const sid = status.snapshot_id;
  const [metricData, checkpoints, attempts] = await Promise.all([
    api(`${url}/metrics?limit=1000&snapshot_id=${encodeURIComponent(sid)}`),
    api(`${url}/checkpoints`),
    api(
      `${url}/attempts?attempt=all&limit=1000&snapshot_id=${encodeURIComponent(sid)}`,
    ),
  ]);
  if (run !== selected) return;
  lastMetrics = metricData.records;
  let latestMetric = lastMetrics.at(-1);
  if (metricData.next_cursor && status.completed_step) {
    const latestPage = await api(
      `${url}/metrics?step_num=${status.completed_step}&snapshot_id=${encodeURIComponent(sid)}`,
    );
    if (run !== selected) return;
    latestMetric = latestPage.records[0];
  }
  $("#reward").textContent = pretty(latestMetric?.reward_mean);
  $("#metric-range").textContent = metricData.next_cursor
    ? "图表显示前 1000 个已提交步骤；最新奖励单独读取，其他步骤可用 CLI trace 查询"
    : "图表最后 20 条更新 · 当前 Step 可在结果页追踪";
  $("#metrics-body").replaceChildren(
    ...lastMetrics
      .slice(-20)
      .reverse()
      .map((m) =>
        row([
          m.step_num,
          pretty(m.reward_mean),
          pretty(m.loss),
          m.tokens,
          pretty(m.step_seconds),
        ]),
      ),
  );
  if (view === "running") drawCharts();
  renderDiagnosis(attempts.records, sid);
  const previous = $("#attempt-choice").value;
  $("#attempt-choice").replaceChildren(
    new Option("当前有效轨迹", "current"),
    new Option("全部尝试（含历史）", "all"),
    ...attempts.records.map(
      (a) =>
        new Option(
          `${a.attempt_id} · ${a.validity === "current" ? "当前尝试" : "历史尝试"} · ${a.state}`,
          a.attempt_id,
        ),
    ),
  );
  if ([...$("#attempt-choice").options].some((o) => o.value === previous))
    $("#attempt-choice").value = previous;
  $("#attempts-body").replaceChildren(
    ...[...attempts.records].reverse().map((attempt) => {
      const source = attempt.source_checkpoint;
      return row([
        attempt.attempt_id,
        attempt.state,
        source
          ? `${source.checkpoint_id} / ${source.attempt_id} / Step ${source.step_num}`
          : "首次启动",
        attempt.validity,
        attempt.reason || "—",
      ]);
    }),
  );
  const chosen = $("#checkpoint-choice").value;
  const items = checkpoints.checkpoints;
  $("#checkpoint-choice").replaceChildren(
    ...items
      .slice()
      .reverse()
      .map(
        (c) =>
          new Option(
            `Step ${c.step_num} · ${c.checkpoint_id} · ${c.source_attempt_id}`,
            c.checkpoint_id,
          ),
      ),
  );
  if (items.some((c) => c.checkpoint_id === chosen))
    $("#checkpoint-choice").value = chosen;
  else if (chosen) invalidateRecovery();
  $("#empty-checkpoints").hidden = items.length > 0;
  $("#recovery-progress").textContent =
    `已完成 Step ${status.completed_step} · 最近已发布 Step ${items.at(-1)?.step_num ?? "无"} · 清理 ${status.cleanup_status}。清单的完整性将在预检时重新验证。`;
  updateCommandButtons();
  if (first) {
    $("#trace-step").value = status.completed_step || "";
    $("#resume-form input").value = Math.max(
      status.completed_step + 1,
      data.config.steps,
    );
  }
  if (!eventSnapshot) eventGap();
  if (view === "results") {
    if (!traceSnapshot) await loadTrace();
    else if (
      ["queued", "running", "stopping", "finishing"].includes(status.state)
    )
      await loadEvents(false);
  }
}
function renderDiagnosis(records, snapshot) {
  const panel = $("#diagnosis");
  if (panel.dataset.snapshot === snapshot && panel.childElementCount) return;
  panel.dataset.snapshot = snapshot;
  panel.replaceChildren();
  const failures = records.filter((a) => a.state === "failed").reverse();
  panel.hidden = !failures.length;
  for (const attempt of failures) {
    const event = attempt.failure_event;
    const detail = event?.details || {};
    const ack = detail.ack;
    const rank = ack?.rank ?? detail.rank;
    const card = el("article", undefined, "fault-card");
    const body = el("div");
    const title = el("h3", [
      attempt.validity === "current" ? "训练失败" : "历史故障",
      event && "第 " + event.step_num + " 步",
      ack ? "更新回执被拒绝" : detail.stage,
      rank != null && "Rank " + rank,
    ].filter(Boolean).join("　·　"));
    body.append(title, el("p", detail.reason === "unexpected attempt_id"
      ? "回执中的训练尝试编号与本次请求不符，主控拒绝提交这次更新。"
      : detail.reason || attempt.reason || "没有记录结束原因。"));
    const source = records.find((a) => a.source_checkpoint?.attempt_id === attempt.attempt_id);
    if (source) {
      const step = source.source_checkpoint.step_num;
      body.append(el("span", "后续训练从第 " + step + " 步的检查点恢复，从第 " + (step + 1) + " 步重新计算。"));
    }
    const raw = el("details");
    raw.append(el("summary", "原始记录"), el("pre", JSON.stringify({
      attempt_id: attempt.attempt_id, reason: attempt.reason, event
    }, null, 2)));
    body.append(raw);
    card.append(body);
    if (event) {
      const jump = el("button", "定位故障");
      jump.addEventListener("click", async () => {
        $("#errors-only").checked = true;
        resetTrace();
        $("#attempt-choice").value = attempt.attempt_id;
        $("#include-uncommitted").disabled = false;
        $("#include-uncommitted").checked = true;
        $("#trace-step").value = event.step_num;
        traceSnapshot = snapshot;
        const pending = loadTrace();
        const sequence = traceSequence;
        try {
          await pending;
          if (sequence !== traceSequence || view !== "results") return;
          const target = $(".event-panel");
          const hit = [...$("#events-body").rows].find((line) =>
            line.cells[1].textContent === event.event &&
            line.cells[4].textContent === (ack?.token?.request_id || detail.request_id || "—"));
          if (hit) {
            hit.tabIndex = -1;
            hit.focus({ preventScroll: true });
            hit.scrollIntoView({ block: "center" });
          } else {
            target.scrollIntoView({ block: "start" });
            message("已筛选故障步骤，请展开原始记录查看故障详情。");
          }
        } catch (error) {
          if (sequence === traceSequence) message(error.message, true);
        }
      });
      card.append(jump);
    } else body.append(el("p", "缺少可定位的阶段事件，请查看原始记录。"));
    panel.append(card);
  }
}
function filters(includeRequest = false) {
  const result = { attempt: $("#attempt-choice").value, limit: "20" };
  const step = $("#trace-step").value;
  if (step) result.step_num = step;
  const group = $("#trace-group").value.trim(),
    sample = $("#trace-sample").value.trim(),
    request = $("#trace-request").value.trim();
  if (group) result.group_id = group;
  if (sample) result.sample_id = sample;
  if (includeRequest && request) result.request_id = request;
  if ($("#include-uncommitted").checked) result.include_uncommitted = "true";
  return result;
}
const missingLabels = {
  no_attempt: "尚无尝试记录",
  attempt_not_found: "没有这个 Attempt",
  step_not_recorded: "该步骤尚未记录",
  step_uncommitted: "该步骤未提交；可指定 Attempt 并启用诊断记录",
  record_not_found: "此筛选下没有记录",
  step_inherited: "该步骤来自恢复前的尝试，请查看当前有效轨迹或来源 Attempt",
};
function eventGap(page = null) {
  const status = runData?.status || {};
  const limit = runData?.config?.event_limit;
  const warnings = [status.event_error, ...(page?.warnings || [])].filter(
    Boolean,
  );
  $("#event-gap").textContent = [
    status.detailed_tracing === false
      ? "详细阶段追踪已关闭，必需样本与生命周期记录仍保留"
      : null,
    `事件缓冲上限 ${showValue(limit)}`,
    `主控丢失 ${status.dropped_events ?? 0}`,
    `Worker 丢失 ${(status.worker_dropped_events || []).join(" / ") || "未记录"}`,
    page ? `本页 ${page.records.length} 条` : null,
    ...warnings,
  ]
    .filter(Boolean)
    .join("，");
}
async function loadTrace(next = false) {
  if (!selected || runData?.status.legacy) return;
  const seq = ++traceSequence;
  const query = filters();
  if (next && traceNext) {
    query.cursor = traceNext;
    traceCursor = traceNext;
  } else traceCursor = null;
  if (traceSnapshot) query.snapshot_id = traceSnapshot;
  const page = await api(`${base()}/samples?${new URLSearchParams(query)}`);
  if (seq !== traceSequence) return;
  samplePage = page;
  traceSnapshot = page.snapshot_id;
  traceNext = page.next_cursor;
  $("#trace-snapshot").textContent =
    `固定截点：${traceSnapshot}。后续训练追加不会改变本次分页；刷新截点读取新记录。`;
  $("#trace-count").textContent =
    `本页 ${page.records.length} 条 · ${page.validity}`;
  $("#trace-next").disabled = !traceNext;
  $("#trace-missing").hidden = !page.missing_reason && !page.warnings?.length;
  $("#trace-missing").textContent = [
    missingLabels[page.missing_reason] || page.missing_reason,
    ...(page.warnings || []),
  ]
    .filter(Boolean)
    .join("；");
  $("#samples-body").replaceChildren(
    ...page.records.map((sample) => {
      const button = el("button", "查看计算", "secondary");
      button.addEventListener("click", () =>
        showSample(sample).catch((e) => message(e.message, true)),
      );
      return row([
        `${sample.attempt_id} / ${sample.step_num}`,
        `${sample.group_id} / ${sample.sample_id}`,
        sample.response,
        `${pretty(sample.reward)} / ${pretty(sample.advantage)}`,
        `${showValue(sample.rollout_rank)} → ${showValue(sample.update_rank)}`,
        el("span", sample.validity, `badge ${sample.validity}`),
        button,
      ]);
    }),
  );
  $("#export").href =
    `${base()}/export?snapshot_id=${encodeURIComponent(traceSnapshot)}`;
  await loadEvents(false);
}
async function showSample(sample) {
  selectedSample = sample;
  const query = {
    attempt: sample.attempt_id,
    step_num: sample.step_num,
    group_id: sample.group_id,
    snapshot_id: traceSnapshot,
    limit: 1000,
    include_uncommitted: sample.validity === "uncommitted",
  };
  const page = await api(`${base()}/samples?${new URLSearchParams(query)}`);
  if (selectedSample !== sample) return;
  $("#sample-detail").hidden = false;
  $("#sample-title").textContent =
    `${sample.group_id} / ${sample.sample_id} · Step ${sample.step_num}`;
  $("#sample-provenance").textContent =
    `${runData?.status.design_fixture ? "设计示例 · 合成记录，未执行训练 · " : ""}${sample.run_id} / ${sample.attempt_id} · ${sample.validity} · 采样版本 v${showValue(sample.sampling_version)} · 记录 ${sample.record_status || "未记录"}`;
  $("#sample-prompt").textContent = `问题：${showValue(sample.prompt)}`;
  $("#sample-response").textContent = `回答：${showValue(sample.response)}`;
  $("#group-body").replaceChildren(
    ...page.records.map((item) => {
      const line = row([
        item.sample_id,
        item.response,
        pretty(item.reward),
        pretty(item.advantage),
        item.rollout_rank,
        item.update_rank,
        item.sample_valid_tokens,
      ]);
      if (item.sample_id === sample.sample_id)
        line.className = "selected-sample";
      return line;
    }),
  );
  facts("#sample-facts", [
    ["奖励 / 优势", `${pretty(sample.reward)} / ${pretty(sample.advantage)}`],
    [
      "组均值 / 总体标准差",
      `${pretty(sample.group_mean)} / ${pretty(sample.group_std)}`,
    ],
    [
      "采样 / 更新 Rank",
      `${showValue(sample.rollout_rank)} / ${showValue(sample.update_rank)}`,
    ],
    [
      "有效 Token：样本 / Rank / 全局",
      `${showValue(sample.sample_valid_tokens)} / ${showValue(sample.rank_valid_tokens)} / ${showValue(sample.global_valid_tokens)}`,
    ],
    [
      "Rank 数 W / 损失缩放 W/M",
      `${showValue(sample.world_size)} / ${pretty(sample.loss_scale)}`,
    ],
    ["奖励规则", sample.reward_rule],
  ]);
  const omitted = sample.missing_fields || [];
  $("#sample-missing").hidden =
    sample.record_status !== "incomplete" && !omitted.length;
  $("#sample-missing").textContent =
    `记录缺失：${omitted.join(", ") || "字段未完整采集"}。阶段：${sample.failure_stage || "未记录"}。${sample.error || ""}`;
  $("#token-body").replaceChildren(
    ...(sample.token_ids || []).map((id, index) => {
      const mask = sample.response_mask?.[index],
        attention = sample.attention_mask?.[index];
      const role =
        mask === 1
          ? "参与回答损失"
          : attention === 0
            ? "padding，不参与"
            : index === 0
              ? "首位置，不参与"
              : "问题/非回答，不参与";
      const line = row([
        index,
        id,
        attention,
        mask,
        mask === 0 ? "—（非损失位置）" : pretty(sample.old_logprob?.[index]),
        role,
      ]);
      if (mask === 1) line.className = "active-token";
      return line;
    }),
  );
  $("#sample-formula").textContent =
    `优势 A = (奖励 r − 组均值 μ) / (总体标准差 σ + ε)\nr=${pretty(sample.reward)}，μ=${pretty(sample.group_mean)}，σ=${pretty(sample.group_std)}，ε=${pretty(sample.epsilon)}\n记录的 A=${pretty(sample.advantage)}；零方差组的优势为 0。\nDDP 局部损失 = 有效 Token 损失之和 × W / M\nW=${showValue(sample.world_size)}，M=${showValue(sample.global_valid_tokens)}，记录的缩放=${pretty(sample.loss_scale)}`;
  $("#sample-cli").textContent =
    `nano-verl trace --run-dir runs/${sample.run_id} --attempt ${sample.attempt_id} --step ${sample.step_num} --group ${sample.group_id} --sample ${sample.sample_id} --snapshot ${traceSnapshot} --json${sample.validity === "uncommitted" ? " --include-uncommitted" : ""}`;
  $("#sample-detail").scrollIntoView({ behavior: "smooth", block: "start" });
}
async function loadEvents(next = false) {
  if (!selected || runData?.status.legacy) return;
  const run = selected,
    sequence = traceSequence;
  const f = filters(true);
  const query = { attempt: f.attempt, limit: 50 };
  if (f.step_num) query.step_num = f.step_num;
  if (f.request_id) query.request_id = f.request_id;
  if (traceSnapshot && !next && f.attempt !== "current" && f.attempt !== "all" && $("#include-uncommitted").checked)
    query.snapshot_id = traceSnapshot;
  if (next && eventCursor) {
    query.cursor = eventCursor;
    query.snapshot_id = eventSnapshot;
  } else {
    eventCursor = null;
    eventSnapshot = null;
    $("#events-body").replaceChildren();
  }
  const page = await api(`${base()}/events?${new URLSearchParams(query)}`);
  if (run !== selected || sequence !== traceSequence) return;
  eventSnapshot = page.snapshot_id;
  eventCursor = page.next_cursor;
  for (const item of page.records) {
    const d = item.details || {};
    const ack = d.ack;
    const rejected = item.event === "ack_rejected";
    const locate = el("button", "查看样本", "secondary");
    locate.disabled = item.step_num === null || item.step_num === undefined;
    locate.addEventListener("click", () => {
      $("#errors-only").checked = false;
      $("#trace-step").value = item.step_num;
      resetTraceData();
      const pending = loadTrace();
      const sequence = traceSequence;
      pending.then(() => {
        if (sequence === traceSequence) $("#trace-form").scrollIntoView({ block: "start" });
      }).catch((error) => message(error.message, true));
    });
    const phase = { rollout: "生成回答", reward_and_advantage: "奖励与优势", update: "更新模型",
      step_prepared: "保存样本", step_committed: "提交更新", checkpoint: "保存检查点" };
    const stage = d.stage || item.event || item.kind;
    const line = row([
      `${item.step_num ?? "—"} / ${rejected ? "更新回执被拒绝" : phase[stage] || stage || "—"}`,
      item.event || item.kind,
      `${ack?.rank ?? d.rank ?? "主控"} / ${d.process_id ?? "—"}`,
      d.local_seq,
      ack?.token?.request_id || d.request_id || "—",
      d.duration_s === undefined ? "—" : pretty(d.duration_s),
      locate,
    ]);
    if (item.event === "fail" || rejected) line.className = "event-fail";
    if (rejected) line.classList.add("rejected");
    if (d.request_id || ack?.token?.request_id) {
      line.cells[4].className = "request-code";
      line.cells[4].title = line.cells[4].textContent;
      line.cells[4].tabIndex = 0;
    }
    line.hidden = $("#errors-only").checked && !line.classList.contains("event-fail");
    $("#events-body").append(line);
  }
  $("#events-next").disabled = !eventCursor;
  eventGap(page);
  updateEventVisibility();
}
function updateEventVisibility() {
  $("#no-errors").hidden = !$("#errors-only").checked || !!$("#events-body .event-fail");
}
function invalidateRecovery() {
  recoveryRevision += 1;
  resumePlan = null;
  $("#preflight-panel").hidden = true;
  $("#confirm-resume").disabled = true;
}
function download(value, name) {
  const blob = new Blob([JSON.stringify(value, null, 2)], {
    type: "application/json",
  });
  const href = URL.createObjectURL(blob);
  const link = el("a");
  link.href = href;
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(href), 1000);
}

function drawChart(id, key, color) {
  const canvas = $(id),
    width = canvas.clientWidth,
    height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio;
  canvas.height = height * ratio;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const points = lastMetrics.filter(
    (item) => Number.isFinite(item[key]) && Number.isFinite(item.step),
  );
  $(key === "loss" ? "#loss-empty" : "#reward-empty").hidden =
    points.length > 0;
  if (!points.length) return;
  let min = Math.min(...points.map((item) => item[key])),
    max = Math.max(...points.map((item) => item[key]));
  if (min === max) {
    min -= 0.5;
    max += 0.5;
  }
  const left = 48,
    right = 15,
    top = 12,
    bottom = 24;
  const first = points[0].step,
    last = points.at(-1).step;
  ctx.font = "11px system-ui";
  for (let index = 0; index < 4; index++) {
    const y = top + (index * (height - top - bottom)) / 3;
    ctx.strokeStyle = "#edf1f6";
    ctx.beginPath();
    ctx.moveTo(left, y);
    ctx.lineTo(width - right, y);
    ctx.stroke();
    ctx.fillStyle = "#7b889a";
    ctx.fillText(pretty(max - (index * (max - min)) / 3).slice(0, 7), 0, y + 4);
  }
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.beginPath();
  const coordinates = points.map((item) => [
    left +
      ((item.step - first) / Math.max(1, last - first)) *
        (width - left - right),
    top + ((max - item[key]) / (max - min)) * (height - top - bottom),
  ]);
  coordinates.forEach(([x, y], index) =>
    index ? ctx.lineTo(x, y) : ctx.moveTo(x, y),
  );
  ctx.stroke();
  ctx.fillStyle = color;
  for (const [x, y] of coordinates) {
    ctx.beginPath();
    ctx.arc(x, y, 2.4, 0, Math.PI * 2);
    ctx.fill();
  }
  ctx.fillStyle = "#7b889a";
  ctx.fillText(`step ${first}`, left, height - 3);
  if (last !== first)
    ctx.fillText(String(last), width - right - 15, height - 3);
}
function drawCharts() {
  drawChart("#reward-chart", "reward_mean", "#255fe5");
  drawChart("#loss-chart", "loss", "#1b785a");
}
async function refresh() {
  if (polling) return;
  polling = true;
  try {
    if (view === "list") await listRuns();
    else if (view === "create") await refreshCommandState();
    else if (view === "running") await detail();
    else if (view === "results")
      await Promise.all([detail(), refreshCommandState()]);
  } finally {
    polling = false;
    if (needsEventRecovery) {
      needsEventRecovery = false;
      if (view === "results" && selected)
        await loadEvents(false).catch((error) => message(error.message, true));
    }
  }
}
for (const tab of document.querySelectorAll("[role=tab]"))
  tab.addEventListener("click", () => show(tab.dataset.view));
$("#new-run").addEventListener("click", () => show("create"));
$("#refresh").addEventListener("click", () =>
  refresh().catch((e) => message(e.message, true)),
);
$("#config-form").addEventListener(
  "input",
  () => ($("#validation").textContent = ""),
);
$("#validate").addEventListener("click", async () => {
  if (!$("#config-form").reportValidity()) return;
  try {
    const data = await command("/api/validate", { config: configFromForm() });
    $("#validation").textContent =
      `检查通过：${data.dataset_rows} 条数据；模型、分词器、硬件和完整输入均已检查。`;
    message("");
  } catch (e) {
    message(e.message, true);
  }
});
$("#config-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("#launch").disabled) return;
  try {
    const result = await command("/api/runs", { config: configFromForm() });
    commandBlocker = null;
    selectRun(result.run_id);
  } catch (e) {
    message(e.message, true);
  }
  updateCommandButtons();
});
$("#stop").addEventListener("click", async () => {
  if (!runData || $("#stop").disabled) return;
  const run = selected;
  $("#stop").disabled = true;
  try {
    const result = await command(`${base()}/stop`, {
      attempt_id: runData.status.attempt_id,
    });
    if (run !== selected) return;
    $("#state").textContent = states[result.state] || result.state;
    if (result.state === "stopping")
      message(
        "停止请求已确认。当前 Step 完成后保存检查点，终态等待资源清理确认。",
      );
    await refresh();
  } catch (e) {
    message(e.message, true);
  }
});
$("#resume-form").addEventListener("input", invalidateRecovery);
$("#resume-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  if ($("#resume").disabled) return;
  invalidateRecovery();
  const revision = recoveryRevision;
  try {
    const parameters = {
      steps: Number(new FormData(event.target).get("resume_steps")),
      checkpoint_id: $("#checkpoint-choice").value,
    };
    const plan = await command(`${base()}/preflight`, parameters);
    if (revision !== recoveryRevision) return;
    if (plan.valid)
      resumePlan = {
        ...parameters,
        confirmation_token: plan.confirmation_token,
      };
    facts("#preflight-details", [
      ["检查点", plan.checkpoint_id],
      ["源 Attempt", plan.source_attempt_id],
      [
        "已完成 / 可恢复 Step",
        `${showValue(plan.completed_step)} / ${showValue(plan.recoverable_step)}`,
      ],
      ["重做范围", `${showValue(plan.replay_from)} → ${parameters.steps}`],
      ["完整性与兼容性", plan.valid ? "通过" : "未通过"],
      ["资源清理", plan.cleanup_status],
    ]);
    $("#preflight-panel").hidden = false;
    $("#preflight-errors").replaceChildren(
      ...plan.errors.map((e) => el("li", `${e.field}：${e.message}`)),
    );
    $("#preflight-errors").hidden = !plan.errors.length;
    updateCommandButtons();
  } catch (e) {
    if (revision === recoveryRevision) message(e.message, true);
  }
});
$("#confirm-resume").addEventListener("click", async () => {
  if ($("#confirm-resume").disabled) return;
  const run = selected;
  const plan = resumePlan;
  invalidateRecovery();
  try {
    await command(`${base()}/resume`, { ...plan, confirmed: true });
    commandBlocker = null;
    updateCommandButtons();
    if (run !== selected) return;
    resetTrace();
    runData = null;
    show("running");
    message("已创建新的 Attempt；旧历史保留。");
  } catch (e) {
    if (run === selected) message(e.message, true);
  }
});
$("#attempt-choice").addEventListener("change", () => {
  const current = $("#attempt-choice").value === "current";
  $("#include-uncommitted").disabled = current;
  if (current) $("#include-uncommitted").checked = false;
});
$("#trace-form").addEventListener("submit", (event) => {
  event.preventDefault();
  resetTraceData();
  loadTrace().catch((e) => message(e.message, true));
});
$("#trace-reset").addEventListener("click", () => {
  resetTraceData();
  loadTrace().catch((e) => message(e.message, true));
});
$("#trace-next").addEventListener("click", () =>
  loadTrace(true).catch((e) => message(e.message, true)),
);
$("#errors-only").addEventListener("change", (event) => {
  for (const line of $("#events-body").rows)
    line.hidden = event.target.checked && !line.classList.contains("event-fail");
  updateEventVisibility();
});
$("#refresh-events").addEventListener("click", () =>
  loadEvents(false).catch((e) => message(e.message, true)),
);
$("#events-next").addEventListener("click", () =>
  loadEvents(true).catch((e) => message(e.message, true)),
);
$("#sample-json").addEventListener("click", () => {
  if (selectedSample)
    download(
      { snapshot_id: traceSnapshot, record: selectedSample },
      `${selectedSample.attempt_id}-${selectedSample.step_num}-${selectedSample.sample_id}.json`,
    );
});
$("#derive-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  try {
    derived = await command(`${base()}/derive`, {
      changes: JSON.parse($("#derive-changes").value),
      description: $("#derive-description").value,
    });
    $("#derive-result").hidden = false;
    $("#derive-warning").textContent = derived.multi_factor
      ? "多个配置因素同时改变，比较结果时不能将差异归因于单一因素。"
      : "生成草稿；原实验与检查点不会改变。";
    $("#derive-diff").textContent = JSON.stringify(derived.changes, null, 2);
  } catch (e) {
    message(e.message, true);
  }
});
$("#start-derived").addEventListener("click", async () => {
  if (!derived || $("#start-derived").disabled) return;
  try {
    const result = await command("/api/runs", {
      config: derived.config,
      provenance: derived,
    });
    commandBlocker = null;
    selectRun(result.run_id);
  } catch (e) {
    message(e.message, true);
  }
  updateCommandButtons();
});
window.addEventListener("resize", () => {
  if (view === "running") drawCharts();
});
syncToken()
  .then(refresh)
  .catch((e) => {
    connection(false);
    message(e.message, true);
  });
setInterval(() => {
  if (document.visibilityState === "visible")
    refresh().catch((e) => message(e.message, true));
}, 2500);
