"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const base = new URL(process.env.NANO_CONSOLE_URL || "http://127.0.0.1:8765");
if (!["127.0.0.1", "localhost", "[::1]"].includes(base.hostname))
  throw new Error("Use a loopback console URL");
if (!process.env.NANO_RUNS_ROOT || !process.env.NANO_FAILURE_RUN)
  throw new Error("Set NANO_RUNS_ROOT and NANO_FAILURE_RUN for an isolated test console");

const root = path.resolve(process.env.NANO_RUNS_ROOT);
const output = path.resolve(process.env.NANO_OUTPUT || path.join(__dirname, "../.local/test-results"));
const failureRun = process.env.NANO_FAILURE_RUN;
fs.mkdirSync(output, { recursive: true });

const terminal = new Set(["completed", "stopped", "failed"]);
const finished = (value) => terminal.has(value.state) && value.cleanup_status !== "pending";
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const runPath = (id) => `/api/runs/${encodeURIComponent(id)}`;

async function request(context, url, options) {
  const response = await context.request.fetch(new URL(url, base).href, options);
  return { status: response.status(), value: await response.json() };
}

async function status(context, run) {
  const response = await request(context, runPath(run));
  assert.equal(response.status, 200);
  return response.value.status;
}

async function waitStatus(context, run, predicate) {
  let value;
  const deadline = Date.now() + 180000;
  while (Date.now() < deadline) {
    value = await status(context, run);
    if (predicate(value)) return value;
    await delay(200);
  }
  throw new Error(`Run ${run} did not reach the expected state: ${JSON.stringify(value)}`);
}

async function readMarker(marker) {
  for (let i = 0; i < 200; i++) {
    try {
      return JSON.parse(fs.readFileSync(marker, "utf8"));
    } catch (error) {
      if (error.code !== "ENOENT") throw error;
      await delay(100);
    }
  }
  throw new Error(`Isolated Supervisor did not register ${marker}`);
}

function replaceJson(file, body) {
  const temp = `${file}.test-pending`;
  fs.writeFileSync(temp, JSON.stringify(body));
  fs.renameSync(temp, file);
}

async function formPost(page, selector, endpoint) {
  const received = page.waitForResponse(
    (response) => response.request().method() === "POST" && new URL(response.url()).pathname === endpoint,
  );
  await page.locator(selector).click();
  const response = await received;
  return { status: response.status(), value: await response.json(), request: response.request() };
}

async function notice(page, text) {
  await page.waitForFunction((part) => document.querySelector("#notice").textContent.includes(part), text);
}

async function selectRun(page, run) {
  await page.locator("#tab-list").click();
  await page.locator("#runs-body tr").filter({ hasText: run }).getByRole("button").click();
}

async function start(page) {
  const result = await formPost(page, "#launch", "/api/runs");
  assert.equal(result.status, 201, JSON.stringify(result.value));
  assert.equal(result.value.state, "queued");
  assert.match(result.value.run_id, /^run-[a-z0-9]+$/);
  assert.match(result.value.attempt_id, /^a-[a-z0-9]+$/);
  return result.value;
}

(async () => {
  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}),
  });
  const context = await browser.newContext({ viewport: { width: 1440, height: 1200 } });
  const page = await context.newPage();
  const pageErrors = [];
  const created = [];
  page.on("pageerror", (error) => pageErrors.push(error.message));
  let headers;
  try {
    headers = { "x-nano-verl-token": (await request(context, "/api/csrf")).value.token };
    const failed = await status(context, failureRun);
    assert.equal(failed.failure_stage, "update");
    assert.equal(failed.failure_rank, 0);
    assert.equal(failed.cleanup_status, "succeeded");
    await page.goto(base.href);
    await selectRun(page, failureRun);
    await page.waitForFunction(() => /故障阶段：update · Rank：0/.test(document.querySelector("#run-error").textContent));
    await page.screenshot({ path: path.join(output, "console-recovery-failure.png") });

    await page.locator("#tab-create").click();
    await page.locator('[name="prompts_per_step"]').fill("3");
    await page.locator('[name="group_size"]').fill("3");
    const invalid = await formPost(page, "#validate", "/api/validate");
    assert.equal(invalid.status, 422);
    await notice(page, "prompts_per_step * group_size");
    await page.locator('[name="prompts_per_step"]').fill("2");
    await page.locator('[name="steps"]').fill("10000");
    await page.locator('[name="checkpoint_every"]').fill("5");
    await page.locator('[name="max_new_tokens"]').fill("3");
    const valid = await formPost(page, "#validate", "/api/validate");
    assert.equal(valid.status, 200);
    await page.waitForFunction(() => document.querySelector("#validation").textContent.includes("检查通过"));
    const original = await start(page);
    created.push(original.run_id);
    const run = original.run_id;
    await waitStatus(context, run, (value) => value.state === "running" && value.completed_step >= 6);
    const before = performance.now();
    const stop = await formPost(page, "#stop", `${runPath(run)}/stop`);
    const stopMs = performance.now() - before;
    assert.equal(stop.status, 200);
    assert.equal(stop.value.state, "stopping");
    assert.ok(stopMs < 2000, `Stop acknowledgement took ${stopMs} ms`);
    const stopped = await waitStatus(context, run, finished);
    assert.equal(stopped.state, "stopped");
    assert.equal(stopped.cleanup_status, "succeeded");
    assert.equal(stopped.checkpoint_step, stopped.completed_step);
    const checkpoints = (await request(context, `${runPath(run)}/checkpoints`)).value.checkpoints;
    const c5 = checkpoints.find((item) => item.step_num === 5);
    assert.ok(c5);
    assert.match(c5.checkpoint_id, /^c-[a-f0-9]+$/);

    await page.locator("#tab-results").click();
    await page.locator("#checkpoint-choice").selectOption(c5.checkpoint_id);
    await page.locator('[name="resume_steps"]').fill("7");
    const preflight = await formPost(page, "#resume", `${runPath(run)}/preflight`);
    assert.equal(preflight.status, 200);
    assert.equal(preflight.value.valid, true);
    assert.equal(preflight.value.recoverable_step, 5);
    assert.equal(preflight.value.completed_step, stopped.completed_step);
    await page.waitForFunction((step) =>
      document.querySelector("#preflight-details").textContent.includes(`${step} / 5`),
      stopped.completed_step,
    );
    await page.screenshot({ path: path.join(output, "console-recovery-preflight.png") });

    await page.locator('[name="resume_steps"]').fill("8");
    assert.equal(await page.locator("#confirm-resume").isDisabled(), true);
    await page.locator('[name="resume_steps"]').fill("7");
    await formPost(page, "#resume", `${runPath(run)}/preflight`);
    const manifest = path.join(root, run, "checkpoints", c5.checkpoint_id, "manifest.json");
    const savedManifest = JSON.parse(fs.readFileSync(manifest, "utf8"));
    assert.equal(savedManifest.source_attempt_id, original.attempt_id);
    let stale;
    try {
      replaceJson(manifest, {
        ...savedManifest,
        metadata: { ...savedManifest.metadata, code_hash: "0".repeat(64) },
      });
      stale = await formPost(page, "#confirm-resume", `${runPath(run)}/resume`);
      assert.equal(stale.status, 422);
      await notice(page, "code_hash");
    } finally {
      replaceJson(manifest, savedManifest);
    }
    assert.equal(await page.locator("#confirm-resume").isDisabled(), true);
    await formPost(page, "#resume", `${runPath(run)}/preflight`);
    const recovered = await formPost(page, "#confirm-resume", `${runPath(run)}/resume`);
    assert.equal(recovered.status, 200, JSON.stringify(recovered.value));
    assert.notEqual(recovered.value.attempt_id, original.attempt_id);
    const duplicate = await request(context, `${runPath(run)}/resume`, {
      method: "POST", headers, data: recovered.request.postDataJSON(),
    });
    assert.equal(duplicate.status, 409);
    const resumed = await waitStatus(context, run, finished);
    assert.equal(resumed.state, "completed");
    assert.equal(resumed.cleanup_status, "succeeded");
    assert.equal(resumed.completed_step, 7);
    const replay = await request(context, `${runPath(run)}/resume`, {
      method: "POST", headers, data: recovered.request.postDataJSON(),
    });
    assert.equal(replay.status, 422);
    assert.match(replay.value.detail, /preflight changed/);
    const attempts = (await request(context, `${runPath(run)}/attempts?attempt=all`)).value.records;
    assert.equal(attempts.length, 2);
    for (const attempt of [original.attempt_id, resumed.attempt_id]) {
      const rows = (await request(context, `${runPath(run)}/samples?attempt=${attempt}&step_num=6`)).value.records;
      assert.ok(rows.length > 0 && rows.every((row) => row.attempt_id === attempt));
    }

    await page.locator("#tab-create").click();
    const isolated = await start(page);
    created.push(isolated.run_id);
    const cleanupRun = isolated.run_id;
    const marker = path.join(root, cleanupRun, "attempts", isolated.attempt_id, "occupied.json");
    const owned = await readMarker(marker);
    replaceJson(marker, { ...owned, nonce: "isolated-test-mismatch" });
    const pendingStop = await formPost(page, "#stop", `${runPath(cleanupRun)}/stop`);
    assert.equal(pendingStop.status, 200);
    const rejected = await waitStatus(context, cleanupRun, (value) => value.cleanup_status === "failed");
    assert.equal(rejected.state, "failed");
    assert.equal(rejected.cleanup_outcomes.occupancy, "identity_mismatch");
    assert.ok(fs.existsSync(marker));
    await page.locator("#tab-results").click();
    await page.locator("#recovery-blocker").waitFor();
    assert.equal(await page.locator("#resume").isDisabled(), true);
    const blockedResume = await request(context, `${runPath(run)}/preflight`, {
      method: "POST", headers, data: { steps: 8, checkpoint_id: c5.checkpoint_id },
    });
    assert.equal(blockedResume.status, 200);
    assert.equal(blockedResume.value.valid, false);
    assert.ok(blockedResume.value.errors.some((error) => error.field === "cleanup_status"));
    await page.locator("#tab-create").click();
    await page.waitForFunction((id) => document.querySelector("#launch-blocker").textContent.includes(id), cleanupRun);
    assert.equal(await page.locator("#launch").isDisabled(), true);
    const blocked = await request(context, "/api/runs", {
      method: "POST", headers, data: { config: { device: "cpu" } },
    });
    assert.equal(blocked.status, 409);
    await page.screenshot({ path: path.join(output, "console-recovery-blocked.png") });

    assert.deepEqual(pageErrors, []);
    const evidence = {
      chromium: browser.version(),
      failure: { run: failureRun, attempt: failed.attempt_id, stage: failed.failure_stage, rank: failed.failure_rank },
      original: { run, attempt: original.attempt_id, completed_step: stopped.completed_step, cleanup: stopped.cleanup_status },
      stop_acknowledgement_ms: Math.round(stopMs),
      preflight: { checkpoint_id: c5.checkpoint_id, completed_step: stopped.completed_step, recoverable_step: 5 },
      stale_status: stale.status,
      duplicate_status: duplicate.status,
      replay_status: replay.status,
      resumed: { attempt: resumed.attempt_id, completed_step: resumed.completed_step, cleanup: resumed.cleanup_status },
      attempts: attempts.length,
      retained_cleanup: { run: cleanupRun, status: rejected.cleanup_status, outcome: rejected.cleanup_outcomes.occupancy, new_start_status: blocked.status },
    };
    fs.writeFileSync(path.join(output, "console-recovery-live.json"), JSON.stringify(evidence, null, 2) + "\n");
    console.log(JSON.stringify(evidence, null, 2));
  } finally {
    try {
      for (const id of created) {
        const current = await status(context, id);
        if (!terminal.has(current.state)) {
          await request(context, `${runPath(id)}/stop`, {
            method: "POST", headers, data: { attempt_id: current.attempt_id },
          });
          await waitStatus(context, id, finished);
        }
      }
    } finally {
      await browser.close();
    }
  }
})().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
