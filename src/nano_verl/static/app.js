"use strict";
const $ = (selector) => document.querySelector(selector);
const states = {queued:"准备中",starting:"启动中",running:"运行中",completed:"已完成",failed:"失败",stopped:"已停止",interrupted:"已中断",cancelled:"已取消",stopping:"停止中"};
const terminal = new Set(["completed", "failed", "stopped", "interrupted", "cancelled"]);
let token = "", selected = localStorage.getItem("nano-verl-run") || "", view = "list", polling = false;
let lastMetrics = [];
const pretty = (value) => typeof value === "number" && Number.isFinite(value) ? Number(value.toPrecision(5)).toString() : "—";
function message(text, error = false) { const notice = $("#notice"); notice.textContent = text; notice.classList.toggle("error", error); notice.hidden = !text; }
async function api(path, options = {}) {
  const response = await fetch(path, {...options, headers:{"Content-Type":"application/json", "X-Nano-Verl-Token":token, ...options.headers}});
  const data = await response.json();
  if (!response.ok) throw new Error(typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail));
  return data;
}
function el(tag, text, cls) { const node = document.createElement(tag); if (text !== undefined) node.textContent = String(text); if (cls) node.className = cls; return node; }
function row(values) { const tr = el("tr"); for (const value of values) { const td = el("td"); value instanceof Node ? td.append(value) : td.textContent = value == null ? "—" : String(value); tr.append(td); } return tr; }
function show(name) {
  view = name;
  for (const panel of document.querySelectorAll(".view")) panel.hidden = panel.id !== `view-${name}`;
  for (const tab of document.querySelectorAll("[role=tab]")) tab.setAttribute("aria-selected", String(tab.dataset.view === name));
  if (name === "running") requestAnimationFrame(drawCharts);
  refresh().catch(error => message(error.message, true));
}
function selectRun(id, destination = "running") { selected = id; localStorage.setItem("nano-verl-run", id); message(""); show(destination); }
async function listRuns() {
  const data = await api("/api/runs");
  const body = $("#runs-body"); body.replaceChildren();
  $("#empty-list").hidden = data.runs.length > 0;
  $("#runs-table").hidden = data.runs.length === 0;
  for (const run of data.runs) {
    const name = el("span", run.run_id, "run-id");
    const badge = el("span", states[run.state] || run.state || "未启动", `badge ${Object.hasOwn(states,run.state) ? run.state : ""}`);
    const button = el("button", "查看", "secondary"); button.addEventListener("click", () => selectRun(run.run_id));
    const date = run.created_at ? new Date(typeof run.created_at === "number" ? run.created_at * 1000 : run.created_at).toLocaleString() : "—";
    body.append(row([name,badge,`${run.step || 0} / ${run.total_steps || "—"}`,run.phase,date,button]));
  }
}
function configFromForm() {
  const fields = new FormData($("#config-form"));
  const config = {model:{kind:fields.get("model_kind"),path:fields.get("model_path") || null},device:fields.get("device"),data_path:fields.get("data_path") || null,logging:fields.get("logging")};
  for (const key of ["world_size","steps","prompts_per_step","group_size","max_new_tokens","temperature","learning_rate","clip_ratio","seed","checkpoint_every","timeout_seconds","max_minutes"]) config[key] = Number(fields.get(key));
  return config;
}
async function detail() {
  if (!selected) return;
  const base = `/api/runs/${encodeURIComponent(selected)}`;
  const [data, metricData, sampleData, checkpointData] = await Promise.all([api(base),api(`${base}/metrics`),api(`${base}/samples`),api(`${base}/checkpoints`)]);
  const status = data.status;
  for (const label of document.querySelectorAll(".selected-run")) label.textContent = selected;
  $("#state").textContent = states[status.state] || status.state || "—";
  $("#step").textContent = `${status.step || 0} / ${status.total_steps || "—"}`;
  $("#phase").textContent = status.phase || "—";
  $("#progress").max = status.total_steps || 1;
  $("#progress").value = status.step || 0;
  $("#run-error").textContent = status.error || ""; $("#run-error").hidden = !status.error;
  $("#stop").disabled = terminal.has(status.state);
  lastMetrics = metricData.metrics;
  $("#reward").textContent = pretty(lastMetrics.at(-1)?.reward_mean);
  $("#metrics-body").replaceChildren(...[...lastMetrics].reverse().slice(0,20).map(item => row([item.step,pretty(item.reward_mean),pretty(item.loss),item.tokens,pretty(item.step_seconds)])));
  if (view === "running") drawCharts();
  $("#saved-config").textContent = JSON.stringify(data.config,null,2);
  $("#samples-body").replaceChildren(...[...sampleData.samples].reverse().map(item => row([`${item.step_num} / ${item.rollout_rank}`,`${item.group_id} / ${item.sample_id}`,item.prompt,item.response,`${pretty(item.reward)} / ${pretty(item.advantage)}`,item.sampling_version])));
  const checkpoints = checkpointData.checkpoints;
  $("#empty-checkpoints").hidden = checkpoints.length > 0;
  $("#checkpoints").replaceChildren(...checkpoints.map(item => { const li = el("li"); li.append(el("code",item.checkpoint_id)); if (item.step_num !== undefined) li.append(el("span",` · 第 ${item.step_num} 步`)); return li; }));
  $("#resume").disabled = !terminal.has(status.state) || !checkpoints.length;
  $("#export").href = `${base}/export`; $("#export").setAttribute("aria-disabled","false");
}
function drawChart(id, key, color) {
  const canvas = $(id), width = canvas.clientWidth, height = canvas.clientHeight;
  if (!width || !height) return;
  const ratio = window.devicePixelRatio || 1;
  canvas.width = width * ratio; canvas.height = height * ratio;
  const ctx = canvas.getContext("2d"); ctx.scale(ratio,ratio);
  const points = lastMetrics.filter(item => Number.isFinite(item[key]) && Number.isFinite(item.step));
  $(key === "loss" ? "#loss-empty" : "#reward-empty").hidden = points.length > 0;
  if (!points.length) return;
  let min = Math.min(...points.map(item=>item[key])), max = Math.max(...points.map(item=>item[key]));
  if (min === max) { min -= 0.5; max += 0.5; }
  const left=48,right=15,top=12,bottom=24;
  const first=points[0].step,last=points.at(-1).step;
  ctx.font="11px system-ui";
  for (let index=0;index<4;index++) { const y=top+index*(height-top-bottom)/3; ctx.strokeStyle="#edf1f6";ctx.beginPath();ctx.moveTo(left,y);ctx.lineTo(width-right,y);ctx.stroke();ctx.fillStyle="#7b889a";ctx.fillText(pretty(max-index*(max-min)/3).slice(0,7),0,y+4); }
  ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();
  const coordinates=points.map(item=>[left+(item.step-first)/Math.max(1,last-first)*(width-left-right),top+(max-item[key])/(max-min)*(height-top-bottom)]);
  coordinates.forEach(([x,y],index)=>index?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();
  ctx.fillStyle=color;for(const [x,y] of coordinates){ctx.beginPath();ctx.arc(x,y,2.4,0,Math.PI*2);ctx.fill();}
  ctx.fillStyle="#7b889a";ctx.fillText(`step ${first}`,left,height-3);if(last!==first)ctx.fillText(String(last),width-right-15,height-3);
}
function drawCharts(){drawChart("#reward-chart","reward_mean","#255fe5");drawChart("#loss-chart","loss","#1b785a");}
async function refresh(){if(polling)return;polling=true;try{if(view==="list")await listRuns();else if(view==="running"||view==="results")await detail();}finally{polling=false;}}
for (const tab of document.querySelectorAll("[role=tab]")) tab.addEventListener("click",()=>show(tab.dataset.view));
$("#new-run").addEventListener("click",()=>show("create"));
$("#refresh").addEventListener("click",()=>refresh().catch(error=>message(error.message,true)));
$("#config-form").addEventListener("input",()=>$("#validation").textContent="");
$("#validate").addEventListener("click",async()=>{if(!$("#config-form").reportValidity())return;try{await api("/api/validate",{method:"POST",body:JSON.stringify({config:configFromForm()})});$("#validation").textContent="配置检查通过";message("");}catch(error){message(error.message,true);}});
$("#config-form").addEventListener("submit",async(event)=>{event.preventDefault();$("#launch").disabled=true;try{const data=await api("/api/runs",{method:"POST",body:JSON.stringify({config:configFromForm()})});selectRun(data.run_id);}catch(error){message(error.message,true);}finally{$("#launch").disabled=false;}});
$("#stop").addEventListener("click",async()=>{if(!selected)return;$("#stop").disabled=true;try{await api(`/api/runs/${encodeURIComponent(selected)}/stop`,{method:"POST",body:"{}"});message("停止请求已保存，训练将在安全边界结束。当前阶段可能需要一段时间完成。");}catch(error){message(error.message,true);}});
$("#resume-form").addEventListener("submit",async(event)=>{event.preventDefault();if(!selected)return;$("#resume").disabled=true;try{const steps=Number(new FormData(event.target).get("resume_steps"));const base=`/api/runs/${encodeURIComponent(selected)}`;const plan=await api(`${base}/preflight`,{method:"POST",body:JSON.stringify({steps})});if(!plan.valid)throw new Error(JSON.stringify(plan.errors));if(!window.confirm(`恢复来源：${plan.source_attempt_id} / Step ${plan.recoverable_step}\n将从 Step ${plan.replay_from} 重做至 ${steps}。旧历史保留，创建新 Attempt。确认恢复？`))return;await api(`${base}/resume`,{method:"POST",body:JSON.stringify({steps,checkpoint_id:plan.checkpoint_id,confirmed:true,confirmation_token:plan.confirmation_token})});show("running");message("恢复请求已提交。开始更新后，进度会自动刷新。");}catch(error){message(error.message,true);}});
window.addEventListener("resize",()=>{if(view==="running")drawCharts();});
api("/api/csrf").then(data=>{token=data.token;return refresh();}).catch(error=>message(error.message,true));
setInterval(()=>{if(document.visibilityState==="visible")refresh().catch(error=>message(error.message,true));},2500);
