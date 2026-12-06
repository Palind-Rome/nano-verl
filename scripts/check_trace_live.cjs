"use strict";

const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");

const base = process.env.NANO_CONSOLE_URL || "http://127.0.0.1:8765";
if (!["127.0.0.1", "localhost", "::1", "[::1]"].includes(new URL(base).hostname))
  throw new Error("Use a loopback console URL");

const output = path.resolve(
  process.env.NANO_OUTPUT || path.join(__dirname, "../.local/test-results"),
);
fs.mkdirSync(output, { recursive: true });

const config = {
  model: { kind: "tiny", hidden_size: 8 },
  device: "cpu",
  world_size: 2,
  steps: Number(process.env.NANO_TRACE_STEPS || 300),
  prompts_per_step: 2,
  group_size: 2,
  max_new_tokens: 4,
  checkpoint_every: 20,
  timeout_seconds: 120,
  max_minutes: 30,
};

const sleep = (ms) => new Promise((resolve) => setTimeout(resolve, ms));

async function request(url, options = {}, token = "") {
  const response = await fetch(new URL(url, base), {
    ...options,
    headers: {
      "Content-Type": "application/json",
      "X-Nano-Verl-Token": token,
      ...options.headers,
    },
  });
  const value = await response.json();
  if (!response.ok)
    throw new Error(
      `${response.status} ${typeof value.detail === "string" ? value.detail : JSON.stringify(value.detail)}`,
    );
  return value;
}

async function waitForStatus(run, predicate, timeout = 120000) {
  const deadline = Date.now() + timeout;
  let value;
  while (Date.now() < deadline) {
    value = (await request(`/api/runs/${encodeURIComponent(run)}`)).status;
    if (predicate(value)) return value;
    await sleep(250);
  }
  throw new Error(`Run ${run} did not reach the expected state: ${JSON.stringify(value)}`);
}

async function stopAndWait(run, attempt, timeout = 120000) {
  await request(
    `/api/runs/${encodeURIComponent(run)}/stop`,
    { method: "POST", body: JSON.stringify({ attempt_id: attempt }) },
    token,
  );
  return waitForStatus(
    run,
    (value) =>
      ["completed", "stopped", "failed"].includes(value.state) &&
      value.cleanup_status === "succeeded",
    timeout,
  );
}

let token = "";

(async () => {
  token = (await request("/api/csrf")).token;
  const created = await request(
    "/api/runs",
    { method: "POST", body: JSON.stringify({ config }) },
    token,
  );
  const run = created.run_id;
  const attempt = created.attempt_id;
  await waitForStatus(
    run,
    (value) => value.attempt_id === attempt && (value.completed_step || 0) >= 1,
  );

  const browser = await chromium.launch({
    headless: true,
    ...(process.env.CHROMIUM_PATH ? { executablePath: process.env.CHROMIUM_PATH } : {}),
  });
  try {
    const context = await browser.newContext({ viewport: { width: 1440, height: 1200 } });
    const page = await context.newPage();
    const errors = [];
    page.on("pageerror", (error) => errors.push(error.message));
    await page.goto(base);
    await page
      .locator("#runs-body tr")
      .filter({ hasText: run })
      .getByRole("button")
      .click();
    await page.locator("#tab-results").click();
    await page.locator("#samples-body tr").first().waitFor();
    await page.locator("#attempts-body tr").first().waitFor();
    await page.locator("#events-body tr").first().waitFor();

    assert.equal(await page.locator("#attempts-body tr").count(), 1);
    const eventTexts = await page.locator("#events-body tr").allInnerTexts();
    assert.ok(eventTexts.some((text) => /stage_enter/.test(text)));
    assert.ok(eventTexts.some((text) => /stage_exit/.test(text)));
    assert.ok(eventTexts.some((text) => /rollout-/.test(text)));

    const requestId = eventTexts
      .map((text) => text.match(/rollout-[0-9a-f]+/))
      .find(Boolean)?.[0];
    assert.ok(requestId, "A rollout request id must be visible");
    await page.locator("#trace-request").fill(requestId);
    await page.locator("#trace-form button").click();
    await page.waitForFunction(
      (value) =>
        [...document.querySelectorAll("#events-body tr")].length > 0 &&
        [...document.querySelectorAll("#events-body tr")].every(
          (row) => row.children[4].textContent === value,
        ),
      requestId,
    );
    const filteredEvents = await page.locator("#events-body tr").count();
    assert.ok(filteredEvents >= 2);

    const eventStep = Number(
      (await page.locator("#events-body tr").first().locator("td").first().innerText()).split(
        " / ",
      )[0],
    );
    assert.ok(eventStep >= 1);
    await page.locator("#events-body tr").first().getByRole("button").click();
    await page.waitForFunction(
      (step) => document.querySelector("#trace-step").value === String(step),
      eventStep,
    );
    await page.locator("#samples-body tr").first().waitFor();
    await page
      .locator("#samples-body tr")
      .first()
      .getByRole("button", { name: "查看计算" })
      .click();
    await page.locator("#sample-detail").waitFor({ state: "visible" });
    assert.ok((await page.locator("#token-body tr").count()) > 0);
    assert.match(await page.locator("#sample-cli").textContent(), /--snapshot rs2:/);

    const sampleTitle = await page.locator("#sample-title").innerText();
    const sampleId = sampleTitle.split(" / ")[1].split(" · ")[0];
    const sampleGroup = sampleTitle.split(" / ")[0];
    const sampleStep = Number(sampleTitle.split("Step ")[1]);
    const webSample = await request(
      `/api/runs/${encodeURIComponent(run)}/samples?attempt=${encodeURIComponent(attempt)}&step_num=${sampleStep}&group_id=${encodeURIComponent(sampleGroup)}&sample_id=${encodeURIComponent(sampleId)}&snapshot_id=${encodeURIComponent(
        (await page.locator("#trace-snapshot").innerText()).match(/rs2:\S+?(?=。)/)[0],
      )}`,
    );
    assert.equal(webSample.records.length, 1);
    fs.writeFileSync(
      path.join(output, "web-sample.json"),
      JSON.stringify({ snapshot_id: webSample.snapshot_id, record: webSample.records[0] }, null, 2),
    );

    await page.locator("#sample-detail").scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(output, "console-trace-live.png") });

    const before = (await request(`/api/runs/${encodeURIComponent(run)}`)).status;
    await context.setOffline(true);
    await page.locator("#connection.offline").waitFor();
    assert.match(await page.locator("#connection").innerText(), /连接中断/);
    await page.locator("#connection").scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(output, "console-trace-offline.png") });
    await sleep(5000);
    const during = (await request(`/api/runs/${encodeURIComponent(run)}`)).status;
    assert.equal(during.attempt_id, before.attempt_id);
    assert.ok((during.completed_step || 0) >= (before.completed_step || 0));
    assert.ok(!["completed", "stopped", "failed"].includes(during.state));
    await context.setOffline(false);
    await page.waitForFunction(
      () => !document.querySelector("#connection").classList.contains("offline"),
    );
    assert.match(await page.locator("#connection").innerText(), /已连接/);
    await page.locator("#events-body tr").first().waitFor();
    await page.locator(".event-panel").scrollIntoViewIfNeeded();
    await page.screenshot({ path: path.join(output, "console-trace-events.png") });

    let cli = null;
    if (process.env.NANO_CLI_JSON) {
      cli = JSON.parse(fs.readFileSync(process.env.NANO_CLI_JSON, "utf8"));
      assert.equal(cli.snapshot_id, webSample.snapshot_id);
      assert.deepEqual(cli.record, webSample.records[0]);
    }

    const stopped = await stopAndWait(run, attempt);
    assert.equal(stopped.cleanup_status, "succeeded");
    assert.deepEqual(errors, []);
    const evidence = {
      evidence_kind: "real-training-browser",
      run_id: run,
      attempt_id: attempt,
      snapshot_id: webSample.snapshot_id,
      request_id: requestId,
      sample: { group_id: sampleGroup, sample_id: sampleId, step_num: sampleStep },
      final_state: stopped.state,
      cli_equal: Boolean(cli),
      checks: [
        "attempt history",
        "stage enter and exit events",
        "request id filter",
        "event to sample navigation",
        "token and mask detail",
        "browser disconnect keeps training running",
        "reconnect reloads persisted events",
        ...(cli ? ["same sample CLI JSON"] : []),
      ],
      screenshots: [
        "console-trace-live.png",
        "console-trace-offline.png",
        "console-trace-events.png",
      ],
    };
    fs.writeFileSync(path.join(output, "trace-live.json"), JSON.stringify(evidence, null, 2));
    console.log(JSON.stringify(evidence));
  } finally {
    await browser.close();
  }
})().catch(async (error) => {
  console.error(error);
  process.exitCode = 1;
});
