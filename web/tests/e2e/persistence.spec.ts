import { test, expect } from "@playwright/test";
import { mkdir } from "node:fs/promises";
import { resolve } from "node:path";

const RUN_ID = "run_1795829215_e704be";
const SECOND_RUN_ID = "run_1795826643_5b8078";

async function saveStep0Screenshot(page: import("@playwright/test").Page, name: string) {
  const screenshotDir = resolve(process.cwd(), "../screenshots/step0");
  await mkdir(screenshotDir, { recursive: true });
  await page.screenshot({ path: resolve(screenshotDir, name), fullPage: true });
}

test.describe("Persistent Active Run & Chat Persistence", () => {
  test.beforeEach(async ({ page }) => {
    // Clear storage before each test
    await page.goto("http://localhost:5173/");
    await page.evaluate(() => {
      localStorage.clear();
      sessionStorage.clear();
    });
  });

  test("Run bar persists and top tabs preserve active run ID", async ({ page }) => {
    const navigation = page.getByRole("navigation", { name: "Main navigation" });
    // 1. Visit build page with runId
    await page.goto(`http://localhost:5173/build/${RUN_ID}`);

    // Run bar should appear
    const runBar = page.getByRole("region", { name: "Active Run Bar" });
    await expect(runBar).toBeVisible();
    await expect(runBar).toContainText(RUN_ID);

    // 2. Navigate: Build -> Verdict
    await navigation.getByRole("link", { name: /03 Verdict/i }).click();
    await expect(page).toHaveURL(new RegExp(`/verdict/${RUN_ID}`));
    await expect(runBar).toBeVisible();
    await expect(runBar).toContainText(RUN_ID);

    // 3. Navigate: Verdict -> Diffs
    await navigation.getByRole("link", { name: /04 Diffs/i }).click();
    await expect(page).toHaveURL(new RegExp(`/diffs/${RUN_ID}`));
    await expect(runBar).toBeVisible();

    // 4. Navigate: Diffs -> Talk
    await navigation.getByRole("link", { name: /05 Talk to it/i }).click();
    await expect(page).toHaveURL(new RegExp(`/talk/${RUN_ID}`));
    await expect(runBar).toBeVisible();

    // 5. Navigate: Talk -> Archive
    await navigation.getByRole("link", { name: /06 Archive/i }).click();
    await expect(page).toHaveURL(/\/archive/);
    await expect(runBar).toBeVisible();
    await expect(runBar).toContainText(RUN_ID);

    // 6. Navigate: Archive -> Build (should preserve active run)
    await navigation.getByRole("link", { name: /02 Build/i }).click();
    await expect(page).toHaveURL(new RegExp(`/build/${RUN_ID}`));
    await expect(runBar).toBeVisible();
  });

  test("Run bar shows two open runs", async ({ page }) => {
    await page.goto(`http://localhost:5173/build/${RUN_ID}`);
    const runBar = page.getByRole("region", { name: "Active Run Bar" });
    await expect(runBar).toContainText(RUN_ID);
    await page.goto(`http://localhost:5173/build/${SECOND_RUN_ID}`);

    await expect(runBar).toBeVisible();
    await expect(runBar.locator('button[title^="Switch to"]')).toHaveCount(2);
    await expect(runBar).toContainText(SECOND_RUN_ID);
    await saveStep0Screenshot(page, "runbar-two-open-runs.png");
  });

  test("Leaving Build mid-run and returning replays every log event in order", async ({ page }) => {
    const replayRunId = "run_e2e_sse_replay";
    let streamRequests = 0;
    await page.route(`**/api/runs/${replayRunId}/events*`, async (route) => {
      streamRequests += 1;
      const events =
        streamRequests === 1
          ? [{ id: 1, message: "Catch-up event 1" }]
          : [
              { id: 1, message: "Catch-up event 1" },
              { id: 2, message: "Catch-up event 2" },
              { id: 3, message: "Catch-up event 3" },
            ];
      const body = events
        .map(
          ({ id, message }) =>
            `id: ${id}\nevent: log\ndata: ${JSON.stringify({ msg: message })}\n\n`,
        )
        .join("");
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        body,
      });
    });

    await page.goto(`http://localhost:5173/build/${replayRunId}`);
    await expect(page.getByText("Catch-up event 1")).toBeVisible();

    await page.getByRole("link", { name: /01 Brief/i }).click();
    await page.getByRole("link", { name: /02 Build/i }).click();
    await expect(page).toHaveURL(new RegExp(`/build/${replayRunId}`));
    await expect(page.getByText("Catch-up event 1")).toBeVisible();
    await expect(page.getByText("Catch-up event 2")).toBeVisible();
    await expect(page.getByText("Catch-up event 3")).toBeVisible();
    expect(streamRequests).toBeGreaterThanOrEqual(2);
  });

  test("Redirects empty tab URL to active run", async ({ page }) => {
    // Prime active run
    await page.goto(`http://localhost:5173/build/${RUN_ID}`);
    await expect(page.getByRole("region", { name: "Active Run Bar" })).toBeVisible();

    // Navigate to bare /talk without runId
    await page.goto("http://localhost:5173/talk");
    // Should auto-redirect to /talk/${RUN_ID}
    await expect(page).toHaveURL(new RegExp(`/talk/${RUN_ID}`));
  });

  test("Chat persists across tab switches and page reload, resets on confirm", async ({ page }) => {
    test.setTimeout(180_000);
    // Accept dialogs automatically
    page.on("dialog", (dialog) => dialog.accept());

    await page.goto(`http://localhost:5173/talk/${RUN_ID}`);
    const input = page.getByLabel("Message input");
    await expect(input).toBeVisible();

    // Send a message
    const userQuestion =
      "What is the annual leave entitlement for shore staff, and how can employees apply for leave?";
    await input.fill(userQuestion);
    await page.getByRole("button", { name: "Send message" }).click();

    // Verify user message appears
    const log = page.getByRole("log", { name: "Conversation" });
    await expect(log).toContainText(userQuestion);
    await expect(log.locator(".whitespace-pre-wrap")).toHaveCount(2, { timeout: 120_000 });
    await expect(log.locator(".whitespace-pre-wrap").last()).not.toContainText(
      "Consulting document index & model...",
      { timeout: 60_000 },
    );
    await expect(log.locator(".whitespace-pre-wrap").last()).not.toBeEmpty();
    await expect(input).toBeEnabled({ timeout: 120_000 });
    const savedAnswer = await log.locator(".whitespace-pre-wrap").last().innerText();
    expect(savedAnswer).toContain("24");
    expect(savedAnswer.toLowerCase()).toMatch(/manager|apply|request/);
    await expect(log).not.toContainText("couldn't get a response");

    // Wait a brief moment for stream/persistence
    await page.waitForTimeout(1500);

    // Switch to Verdict tab
    await page
      .getByRole("navigation", { name: "Main navigation" })
      .getByRole("link", { name: /03 Verdict/i })
      .click();
    await expect(page).toHaveURL(new RegExp(`/verdict/${RUN_ID}`));

    // Return to Talk tab
    await page
      .getByRole("navigation", { name: "Main navigation" })
      .getByRole("link", { name: /05 Talk to it/i })
      .click();
    await expect(page).toHaveURL(new RegExp(`/talk/${RUN_ID}`));

    // Message must still be present
    await expect(page.getByRole("log", { name: "Conversation" })).toContainText(savedAnswer);

    // Reload page
    await page.reload();
    await expect(page.getByRole("log", { name: "Conversation" })).toContainText(userQuestion);
    await expect(
      page.getByRole("log", { name: "Conversation" }).locator(".whitespace-pre-wrap").last(),
    ).toHaveText(savedAnswer);
    await saveStep0Screenshot(page, "chat-after-tab-switch-and-refresh.png");

    // Reset conversation
    await page.getByRole("button", { name: "Reset" }).click();
    await page.waitForTimeout(500);

    // Verify empty state restored
    await expect(page.getByRole("log", { name: "Conversation" })).not.toContainText(userQuestion);
  });

  test("Close run button clears store and navigates to Brief page", async ({ page }) => {
    await page.goto(`http://localhost:5173/build/${RUN_ID}`);
    const runBar = page.getByRole("region", { name: "Active Run Bar" });
    await expect(runBar).toBeVisible();

    // Click Close Run
    await page.getByRole("button", { name: "Close active run" }).click();

    // Should redirect to /brief and remove run bar
    await expect(page).toHaveURL(/\/brief/);
    await expect(page.getByRole("region", { name: "Active Run Bar" })).not.toBeVisible();

    // LocalStorage active run is cleared
    const stored = await page.evaluate(() => localStorage.getItem("forge.activeRun"));
    expect(stored).toBeNull();
  });
});
