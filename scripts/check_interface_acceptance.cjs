"use strict";
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const base = process.env.NANO_CONSOLE_URL;
const output = process.env.NANO_OUTPUT;
const mode = process.env.NANO_ACCEPTANCE_MODE;
assert.ok(base && output && ["performance", "reconnect"].includes(mode));
assert.ok(["127.0.0.1", "localhost", "[::1]"].includes(new URL(base).hostname));
const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms));
const now = () => Number(process.hrtime.bigint());
function distribution(values) {
    const sorted = [...values].sort((a, b) => a - b);
    return {
        count: values.length,
        p95_s: sorted[Math.ceil(values.length * 0.95) - 1],
        max_s: sorted.at(-1),
        mean_s: values.reduce((a, b) => a + b, 0) / values.length,
    };
}
async function request(route, body, token) {
    const response = await fetch(
        new URL(route, base),
        body === undefined
            ? {}
            : {
                  method: "POST",
                  headers: {
                      "Content-Type": "application/json",
                      "X-Nano-Verl-Token": token,
                  },
                  body: JSON.stringify(body),
              },
    );
    const data = await response.json();
    assert.ok(response.ok, JSON.stringify(data));
    return data;
}
async function status(id) {
    return (await request(`/api/runs/${id}`)).status;
}
async function until(id, predicate, timeout = 180000) {
    const end = Date.now() + timeout;
    let latest;
    while (Date.now() < end) {
        latest = await status(id);
        if (predicate(latest)) return latest;
        await delay(100);
    }
    throw new Error("status timeout " + JSON.stringify(latest));
}
const isDone = (s) =>
    ["completed", "stopped", "failed"].includes(s.state) &&
    s.cleanup_status !== "pending";
async function select(page, id) {
    await page.locator("#tab-list").click();
    await page
        .locator("#runs-body tr")
        .filter({ hasText: id })
        .getByRole("button")
        .click();
    await page.locator("#tab-results").click();
    await page.locator("#samples-body tr").first().waitFor();
}
async function queryStep(page, step) {
    await page.locator("#trace-step").fill(String(step));
    const received = page.waitForResponse(
        (r) =>
            new URL(r.url()).pathname.endsWith("/samples") &&
            new URL(r.url()).searchParams.get("step_num") === String(step),
    );
    await page.locator("#trace-form button").click();
    const response = await received;
    assert.equal(response.status(), 200);
    const result = await response.json();
    await page.waitForFunction(
        (expected) =>
            [...document.querySelectorAll("#samples-body tr")].length > 0 &&
            [...document.querySelectorAll("#samples-body tr")].every(
                (r) =>
                    r.children[0].textContent ===
                        expected.attempt_id + " / " + expected.step_num &&
                    r.children[5].textContent === expected.validity,
            ),
        result.records[0],
    );
    return result;
}

async function performanceCheck(page) {
    const recipe = await request("/api/runs");
    assert.equal(recipe.runs.length, 100);
    await page.goto(base);
    await page.locator("#runs-body tr").last().waitFor();
    assert.equal(await page.locator("#runs-body tr").count(), 100);
    const measured = await page.evaluate(async () => {
        let seed = 42;
        const random = (n) => {
            seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0;
            return seed % n;
        };
        async function one(index) {
            const id = "perf-" + String(random(100)).padStart(3, "0");
            const step = random(1000) + 1;
            const list = index % 4 === 0;
            const start = performance.now();
            let error = null;
            try {
                let response = await fetch(
                    list
                        ? "/api/runs"
                        : `/api/runs/${id}/samples?step_num=${step}&limit=2`,
                );
                if (!response.ok) throw new Error("HTTP " + response.status);
                let value = await response.json();
                if (list) {
                    if (value.runs.length !== 100)
                        throw new Error("missing Runs");
                } else {
                    if (value.records.length !== 2 || !value.next_cursor)
                        throw new Error("missing page");
                    response = await fetch(
                        `/api/runs/${id}/samples?step_num=${step}&limit=2&cursor=${encodeURIComponent(value.next_cursor)}`,
                    );
                    if (!response.ok)
                        throw new Error("HTTP " + response.status);
                    const second = await response.json();
                    if (
                        second.snapshot_id !== value.snapshot_id ||
                        second.records.length !== 2 ||
                        second.next_cursor
                    )
                        throw new Error("bad snapshot page");
                    if (
                        new Set(
                            [...value.records, ...second.records].map(
                                (r) => r.sample_id,
                            ),
                        ).size !== 4
                    )
                        throw new Error("duplicated sample");
                }
            } catch (e) {
                error = String(e);
            }
            return {
                kind: list ? "run-list" : "sample-pages",
                seconds: (performance.now() - start) / 1000,
                error,
            };
        }
        for (let i = 0; i < 20; i++) {
            const row = await one(i);
            if (row.error) throw new Error(row.error);
        }
        const output = [];
        let next = 0;
        await Promise.all(
            Array.from({ length: 4 }, async () => {
                while (next < 200) {
                    const i = next++;
                    output.push(await one(i));
                }
            }),
        );
        return output;
    });
    await select(page, "perf-000");
    await queryStep(page, 2); // rendered UI warmup
    const rendered = [];
    for (let i = 0; i < 30; i++) {
        const step = 10 + i * 23;
        const start = performance.now();
        await queryStep(page, step);
        rendered.push((performance.now() - start) / 1000);
    }
    const summary = {
        fetch_concurrency: 4,
        fetch_warmup: 20,
        fetch_operations: 200,
        rendered_filters: distribution(rendered),
        fetch_by_kind: Object.fromEntries(
            ["run-list", "sample-pages"].map((kind) => [
                kind,
                distribution(
                    measured
                        .filter((r) => r.kind === kind)
                        .map((r) => r.seconds),
                ),
            ]),
        ),
        errors: measured.filter((r) => r.error),
        fetch_observations: measured,
        rendered_observations: rendered,
        timing: "browser fetch includes JSON decode and pagination; rendered filter includes Playwright interaction and visible rows; OS cache not flushed",
    };
    await page.screenshot({
        path: path.join(output, "browser-performance.png"),
    });
    fs.writeFileSync(
        path.join(output, "browser.raw.json"),
        JSON.stringify(summary, null, 2),
    );
    assert.equal(summary.errors.length, 0);
    assert.ok(summary.rendered_filters.p95_s <= 2);
    for (const value of Object.values(summary.fetch_by_kind))
        assert.ok(value.p95_s <= 2);
    return summary;
}

async function reconnectCheck(page, context) {
    assert.ok(process.env.NANO_RUNS_ROOT && process.env.NANO_PYTHON);
    const token = (await request("/api/csrf")).token;
    let run = null;
    const raw = {
        observer: `node pid=${process.pid}`,
        clock: "monotonic_ns",
        t_fault: null,
        t_detect: null,
        t_terminate: null,
        t_clean: null,
        unobserved_reason:
            "Browser transport outage only; training continues, so no fault-driven process termination or cleanup.",
    };
    try {
        const config = {
            model: { kind: "tiny", hidden_size: 8 },
            device: "cpu",
            world_size: 2,
            steps: 3,
            prompts_per_step: 2,
            group_size: 2,
            max_new_tokens: 4,
            checkpoint_every: 2,
            event_limit: 100000,
            max_minutes: 2,
        };
        const first = await request("/api/runs", { config }, token);
        run = first.run_id;
        raw.run_id = run;
        raw.original_attempt = first.attempt_id;
        const completed = await until(run, isDone);
        assert.equal(completed.state, "completed");
        assert.equal(completed.cleanup_status, "succeeded");
        const checkpoints = (await request(`/api/runs/${run}/checkpoints`))
            .checkpoints;
        const checkpoint = checkpoints.find(
            (c) => c.source_attempt_id === first.attempt_id && c.step_num === 2,
        );
        assert.ok(checkpoint);
        const plan = await request(
            `/api/runs/${run}/preflight`,
            { steps: 10000, checkpoint_id: checkpoint.checkpoint_id },
            token,
        );
        assert.equal(plan.valid, true);
        const resumed = await request(
            `/api/runs/${run}/resume`,
            {
                steps: 10000,
                checkpoint_id: checkpoint.checkpoint_id,
                confirmed: true,
                confirmation_token: plan.confirmation_token,
            },
            token,
        );
        raw.attempt_id = resumed.attempt_id;
        assert.notEqual(resumed.attempt_id, first.attempt_id);
        await until(run, (s) => s.state === "running" && s.completed_step >= 4);
        await page.goto(base);
        await select(page, run);
        await queryStep(page, 3);
        const before = await status(run);
        assert.equal(before.state, "running");
        raw.before = before.completed_step;
        raw.t_fault = now();
        await context.setOffline(true);
        await page.locator("#connection.offline").waitFor();
        await page.waitForFunction(
            () =>
                !document.querySelector("#notice").hidden &&
                document
                    .querySelector("#notice")
                    .textContent.includes("连接中断"),
        );
        raw.t_detect = now();
        assert.match(
            await page.locator("#connection").innerText(),
            /最近成功读取/,
        );
        await page.locator("#connection").scrollIntoViewIfNeeded();
        await page.screenshot({
            path: path.join(output, "browser-offline.png"),
        });
        const offlineBaseline = await status(run);
        raw.offline_baseline = offlineBaseline.completed_step;
        assert.ok(!isDone(offlineBaseline));
        const during = await until(
            run,
            (s) => s.completed_step > offlineBaseline.completed_step,
            15000,
        );
        raw.during = during.completed_step;
        assert.equal(during.attempt_id, resumed.attempt_id);
        assert.ok(!["failed", "stopped"].includes(during.state));
        await context.setOffline(false);
        await page.waitForFunction(
            () =>
                !document
                    .querySelector("#connection")
                    .classList.contains("offline"),
        );
        await page.waitForFunction(
            () =>
                document.querySelector("#notice").hidden ||
                !document
                    .querySelector("#notice")
                    .textContent.includes("连接中断"),
        );
        await page.locator("#tab-running").click();
        await page.waitForFunction(
            (n) =>
                Number(
                    document
                        .querySelector("#step")
                        .textContent.split("/")[0]
                        .trim(),
                ) >= n,
            raw.during,
        );
        await page.locator("#tab-results").click();
        const current = await queryStep(page, 3);
        assert.ok(
            current.records.every(
                (r) =>
                    r.attempt_id === resumed.attempt_id &&
                    r.validity === "current",
            ),
        );
        await page.locator("#attempt-choice").selectOption(first.attempt_id);
        const historical = await queryStep(page, 3);
        assert.ok(
            historical.records.every(
                (r) =>
                    r.attempt_id === first.attempt_id &&
                    r.validity === "historical",
            ),
        );
        assert.match(
            await page.locator("#samples-body tr").first().innerText(),
            /historical/,
        );
        const sample = historical.records[0];
        const cli = JSON.parse(
            execFileSync(
                process.env.NANO_PYTHON,
                [
                    "-m",
                    "nano_verl.cli",
                    "trace",
                    "--run-dir",
                    path.join(process.env.NANO_RUNS_ROOT, run),
                    "--attempt",
                    sample.attempt_id,
                    "--step",
                    "3",
                    "--group",
                    sample.group_id,
                    "--sample",
                    sample.sample_id,
                    "--snapshot",
                    historical.snapshot_id,
                    "--json",
                ],
                { encoding: "utf8" },
            ),
        );
        assert.deepEqual(cli.records, [sample]);
        raw.same_sample_cli = true;
        raw.snapshot_id = historical.snapshot_id;
        await page.locator("#connection").scrollIntoViewIfNeeded();
        await page.screenshot({
            path: path.join(output, "browser-reconnected.png"),
        });
        await page.locator("#samples-body").scrollIntoViewIfNeeded();
        await page.screenshot({
            path: path.join(output, "browser-reconnected-history.png"),
        });
        await request(
            `/api/runs/${run}/stop`,
            { attempt_id: resumed.attempt_id },
            token,
        );
        const stopped = await until(run, isDone);
        assert.equal(stopped.cleanup_status, "succeeded");
        assert.ok(["completed", "stopped"].includes(stopped.state));
        raw.final_state = stopped.state;
        raw.final_step = stopped.completed_step;
        raw.cleanup_status = stopped.cleanup_status;
        await page.locator("#tab-create").click();
        await page.locator('[name="prompts_per_step"]').fill("3");
        await page.locator('[name="group_size"]').fill("3");
        await page.locator("#validate").click();
        await page.waitForFunction(() =>
            document.querySelector("#notice").textContent.includes("divisible"),
        );
        const operationError = await page.locator("#notice").innerText();
        const refreshed = page.waitForResponse(
            (r) =>
                new URL(r.url()).pathname === "/api/command-state" &&
                r.status() === 200,
        );
        await page.locator("#refresh").click();
        await refreshed;
        assert.equal(await page.locator("#notice").innerText(), operationError);
        raw.checks = [
            "strict Step advance while browser offline",
            "connection notice and last read time",
            "reconnected current progress",
            "resumed current lineage",
            "old Step retained as historical",
            "same historical sample CLI JSON",
            "confirmed cleanup",
            "stale connection notice cleared after reconnect",
            "operation error retained after successful background read",
        ];
        return raw;
    } finally {
        await context.setOffline(false);
        if (run) {
            const value = await status(run);
            if (!isDone(value)) {
                await request(
                    `/api/runs/${run}/stop`,
                    { attempt_id: value.attempt_id },
                    token,
                );
                raw.teardown = await until(run, isDone);
            }
        }
        fs.writeFileSync(
            path.join(output, "browser.raw.json"),
            JSON.stringify(raw, null, 2),
        );
    }
}

(async () => {
    fs.mkdirSync(output, { recursive: true });
    const browser = await chromium.launch({
        headless: true,
        ...(process.env.CHROMIUM_PATH
            ? { executablePath: process.env.CHROMIUM_PATH }
            : {}),
    });
    try {
        const context = await browser.newContext({
            viewport: { width: 1440, height: 1100 },
        });
        const page = await context.newPage();
        const errors = [];
        page.on("pageerror", (e) => errors.push(e.message));
        const result =
            mode === "performance"
                ? await performanceCheck(page)
                : await reconnectCheck(page, context);
        assert.deepEqual(errors, []);
        result.browser_version = browser.version();
        result.node_version = process.version;
        result.playwright_version = require(
            process.env.PLAYWRIGHT_MODULE
                ? path.join(process.env.PLAYWRIGHT_MODULE, "package.json")
                : "playwright/package.json",
        ).version;
        fs.writeFileSync(
            path.join(output, "browser.raw.json"),
            JSON.stringify(result, null, 2),
        );
        console.log(JSON.stringify({ mode, status: "passed", ...result }));
    } finally {
        await browser.close();
    }
})().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
