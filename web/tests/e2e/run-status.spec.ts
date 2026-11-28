import { expect, test } from "@playwright/test";

const terminalRuns = [
  {
    id: "run_e2e_failed_state",
    status: "failed",
    badge: "FAILED",
    heading: "Build Failed",
    reason: "Eval quota was not met.",
    reasonCode: "stage_failed",
    stage: "eval_generator",
  },
  {
    id: "run_e2e_warning_state",
    status: "completed_with_warnings",
    badge: "WARNINGS",
    heading: "Complete",
  },
  {
    id: "run_e2e_cancelled_state",
    status: "cancelled",
    badge: "CANCELLED",
    heading: "Build Cancelled",
  },
] as const;

test.describe("Canonical terminal run states", () => {
  for (const run of terminalRuns) {
    test(`${run.status} is displayed from persisted run state`, async ({ page }) => {
      await page.route(`**/api/runs/${run.id}`, (route) =>
        route.fulfill({
          contentType: "application/json",
          body: JSON.stringify({
            run_id: run.id,
            status: run.status,
            failed_stage: "stage" in run ? run.stage : null,
            failed_reason_code: "reasonCode" in run ? run.reasonCode : null,
            failed_reason: "reason" in run ? run.reason : null,
            agent_name: "Test Agent",
            stages:
              run.status === "failed"
                ? [
                    { name: "eval_generator", status: "failed" },
                    { name: "optimizer", status: "pending" },
                  ]
                : [
                    { name: "intake", status: "done" },
                    { name: "optimizer", status: "done" },
                  ],
          }),
        }),
      );
      await page.route(`**/api/runs/${run.id}/events*`, (route) =>
        route.fulfill({
          contentType: "text/event-stream",
          body: "",
        }),
      );
      await page.route(`**/api/runs/${run.id}/trace`, (route) =>
        route.fulfill({ contentType: "application/json", body: "[]" }),
      );
      await page.route(`**/api/runs/${run.id}/scorecard`, (route) =>
        route.fulfill({ status: 404, contentType: "application/json", body: "{}" }),
      );

      await page.goto(`/build/${run.id}`);
      await expect(page.getByRole("heading", { name: run.heading })).toBeVisible();
      const runBar = page.getByRole("region", { name: "Active Run Bar" });
      await expect(runBar).toContainText(run.badge);
      await expect(runBar).toContainText("Test Agent");

      if (run.status === "failed") {
        await expect(page.getByText("Reason code: stage_failed")).toBeVisible();
        await expect(page.getByText("Eval quota was not met.")).toBeVisible();
        await expect(page.getByRole("button", { name: /Retry from eval_generator/i })).toBeVisible();
      } else {
        await expect(page.getByRole("button", { name: "View Verdict →" })).toHaveCount(
          run.status === "completed_with_warnings" ? 1 : 0,
        );
      }
    });
  }
});
