/** Browser-only design contract. All API replies are explicitly synthetic.
 * This does not claim training, resource cleanup or real network continuity.
 */
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const { chromium } = require(process.env.PLAYWRIGHT_MODULE || "playwright");
const base = process.env.NANO_CONSOLE_URL || "http://127.0.0.1:8765";
if (
    !["127.0.0.1", "localhost", "::1", "[::1]"].includes(new URL(base).hostname)
)
    throw new Error("Use a loopback preview server");
const fixture = JSON.parse(
    fs.readFileSync(
        path.join(__dirname, "../tests/fixtures/console_design.json"),
        "utf8",
    ),
);
const output = path.join(__dirname, "../.local/test-results");
fs.mkdirSync(output, { recursive: true });
const packet = (records) => ({
    schema_version: 2,
    run_id: "r1",
    snapshot_id: fixture.snapshot_id,
    records,
    next_cursor: null,
    validity: "current",
    missing_reason: records.length ? null : "record_not_found",
    warnings: [],
});
(async () => {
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
        await page.route("**/api/**", async (route) => {
            const url = new URL(route.request().url());
            let data;
            if (url.pathname === "/api/csrf") data = { token: "design-only" };
            else if (url.pathname === "/api/runs")
                data = {
                    runs: [
                        fixture.status,
                        {
                            run_id: "legacy",
                            state: "legacy_read_only",
                            legacy: true,
                        },
                    ],
                };
            else if (url.pathname === "/api/runs/legacy")
                data = {
                    status: {
                        run_id: "legacy",
                        state: "legacy_read_only",
                        legacy: true,
                    },
                    config: {},
                };
            else if (url.pathname === "/api/runs/r1")
                data = {
                    status: fixture.status,
                    config: { steps: 6, group_size: 4 },
                };
            else if (url.pathname.endsWith("/samples")) {
                let records = fixture.rows;
                if (url.searchParams.get("sample_id"))
                    records = records.filter(
                        (r) =>
                            r.sample_id === url.searchParams.get("sample_id"),
                    );
                data = { ...packet(records), samples: records };
            } else if (url.pathname.endsWith("/metrics"))
                data = packet([
                    {
                        step_num: 6,
                        step: 6,
                        reward_mean: 0.5,
                        loss: 0.1,
                        tokens: 8,
                        step_seconds: 0.1,
                    },
                ]);
            else if (url.pathname.endsWith("/attempts"))
                data = packet(fixture.attempts);
            else if (url.pathname.endsWith("/checkpoints"))
                data = { checkpoints: fixture.checkpoints };
            else if (url.pathname.endsWith("/events")) data = packet([]);
            else if (url.pathname.endsWith("/preflight")) {
                const body = route.request().postDataJSON();
                const valid = body.steps > 5;
                data = {
                    valid,
                    errors: valid
                        ? []
                        : [
                              {
                                  field: "target_steps",
                                  message: "目标必须超过检查点 Step 5",
                              },
                          ],
                    checkpoint_id: "C5",
                    source_attempt_id: "A0",
                    completed_step: 6,
                    recoverable_step: 5,
                    replay_from: 6,
                    confirmation_token: "design-only",
                };
            } else
                throw new Error("Unexpected design endpoint " + url.pathname);
            await route.fulfill({
                contentType: "application/json",
                body: JSON.stringify(data),
            });
        });
        await page.goto(base);
        await page.locator("#runs-body button").first().click();
        await page.locator("#tab-results").click();
        await page
            .locator("#samples-body tr")
            .filter({ hasText: "G2 / S3" })
            .getByRole("button")
            .click();
        await page.locator("#sample-detail").waitFor({ state: "visible" });
        assert.match(
            await page.locator("#sample-provenance").innerText(),
            /合成记录，未执行训练/,
        );
        assert.equal(await page.locator("#group-body tr").count(), 4);
        assert.equal(await page.locator("#token-body tr").count(), 4);
        assert.equal(await page.locator("#attempts-body tr").count(), 2);
        assert.match(await page.locator("#attempts-body").innerText(), /A0/);
        assert.match(await page.locator("#attempts-body").innerText(), /historical/);
        assert.match(await page.locator("#attempts-body").innerText(), /A1/);
        assert.match(await page.locator("#attempts-body").innerText(), /current/);
        assert.match(
            await page.locator("#sample-facts").innerText(),
            /0 \/ -1/,
        );
        assert.match(
            await page.locator("#sample-facts").innerText(),
            /1 \/ 2 \/ 8/,
        );
        assert.match(
            await page.locator("#sample-facts").innerText(),
            /2 \/ 0.25/,
        );
        assert.match(
            await page.locator("#token-body tr.active-token").innerText(),
            /-0.69/,
        );
        await page.locator("#sample-detail").scrollIntoViewIfNeeded();
        await page.screenshot({
            path: path.join(output, "console-design-s3.png"),
        });
        await page.locator("#resume").click();
        await page.locator("#preflight-panel").waitFor({ state: "visible" });
        assert.match(
            await page.locator("#preflight-details").innerText(),
            /6 → 7/,
        );
        assert.equal(await page.locator("#confirm-resume").isDisabled(), false);
        await page.locator("#preflight-panel").scrollIntoViewIfNeeded();
        await page.screenshot({
            path: path.join(output, "console-design-recovery.png"),
        });
        await page.locator("#resume-form input").fill("5");
        await page.locator("#resume").click();
        await page.locator("#preflight-errors").waitFor({ state: "visible" });
        assert.equal(await page.locator("#confirm-resume").isDisabled(), true);
        await page.locator("#trace-sample").fill("absent");
        await page.locator("#trace-form button").click();
        await page.locator("#trace-missing").waitFor({ state: "visible" });
        assert.match(
            await page.locator("#trace-missing").innerText(),
            /没有记录/,
        );
        assert.equal(
            await page.locator("#connection").getAttribute("class"),
            "connection",
        );
        await page.setViewportSize({ width: 390, height: 844 });
        await page.locator("#tab-results").scrollIntoViewIfNeeded();
        assert.equal(
            await page.evaluate(
                () => document.documentElement.scrollWidth <= window.innerWidth,
            ),
            true,
        );
        await page.locator("#trace-sample").fill("");
        await page.locator("#trace-form button").click();
        await page.locator("#samples-body tr").first().waitFor();
        await page.locator("#tab-list").click();
        await page
            .locator("#runs-body tr")
            .filter({ hasText: "legacy" })
            .getByRole("button")
            .click();
        await page.locator("#state").filter({ hasText: "旧格式" }).waitFor();
        await page.locator("#tab-results").click();
        assert.equal(await page.locator("#samples-body tr").count(), 0);
        assert.equal(await page.locator("#resume").isDisabled(), true);
        assert.deepEqual(errors, []);
        console.log(
            JSON.stringify({
                evidence_kind: "design-fixture-browser",
                checks: [
                    "S3 statistics",
                    "attempt history",
                    "token mask",
                    "two Ranks",
                    "recovery preflight",
                    "failed preflight disabled",
                    "record missing",
                    "mobile width",
                    "Run switch clears stale samples",
                ],
                screenshots: [
                    "console-design-s3.png",
                    "console-design-recovery.png",
                ],
            }),
        );
    } finally {
        await browser.close();
    }
})().catch((error) => {
    console.error(error);
    process.exitCode = 1;
});
