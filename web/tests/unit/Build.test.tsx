import { act, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Build from "@/pages/Build";

type EventCallback = (event: MessageEvent) => void;

let latestEventSource: {
  handlers: Record<string, EventCallback>;
  emit: (type: string, data?: Record<string, unknown>) => void;
} | null = null;

class MockEventSource {
  handlers: Record<string, EventCallback> = {};

  constructor() {
    latestEventSource = this;
  }

  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;

  addEventListener(type: string, callback: EventCallback) {
    this.handlers[type] = callback;
  }

  emit(type: string, data: Record<string, unknown> = {}) {
    this.handlers[type]?.(new MessageEvent(type, { data: JSON.stringify(data) }));
  }

  close() {}
}

function renderBuild() {
  return render(
    <MemoryRouter initialEntries={["/build/run_test"]}>
      <Routes>
        <Route path="/build/:runId" element={<Build />} />
        <Route path="/build" element={<Build />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("02 Build Page", () => {
  beforeEach(() => {
    latestEventSource = null;
    vi.stubGlobal("EventSource", MockEventSource);
    vi.stubGlobal(
      "fetch",
      vi.fn(() => new Promise<Response>(() => {})),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("shows an empty state without a selected run", () => {
    render(
      <MemoryRouter initialEntries={["/build"]}>
        <Routes>
          <Route path="/build" element={<Build />} />
        </Routes>
      </MemoryRouter>,
    );
    expect(screen.getByText(/build queue empty/i)).toBeInTheDocument();
    expect(screen.queryByText(/run_live_demo/i)).not.toBeInTheDocument();
  });

  it("renders pipeline progress heat rail and furnace log", () => {
    renderBuild();
    expect(screen.getByRole("list", { name: /pipeline stages/i })).toBeInTheDocument();
    expect(screen.getByRole("log", { name: /furnace log/i })).toBeInTheDocument();
    expect(screen.getByText(/resource meters/i)).toBeInTheDocument();
    expect(screen.getByText("Agent: pending")).toBeInTheDocument();
    expect(screen.queryByText("Run: run_test")).not.toBeInTheDocument();
  });

  it("uses call-level telemetry without double-counting stage summaries", async () => {
    const trace = [
      { timestamp: 10, event: "stage_started", stage: "optimizer" },
      {
        timestamp: 11,
        stage: "optimizer_agent",
        prompt_tokens: 12,
        completion_tokens: 8,
        latency_ms: 250,
      },
      { timestamp: 12, event: "stage_started", data: { stage: "judge", iteration: 0 } },
      {
        timestamp: 12.5,
        stage: "judge",
        iteration: 0,
        prompt_tokens: 5,
        completion_tokens: 3,
        latency_ms: 500,
      },
      {
        timestamp: 13,
        event: "stage_done",
        data: {
          stage: "judge",
          iteration: 0,
          prompt_tokens: 5,
          completion_tokens: 3,
        },
      },
      { timestamp: 20, event: "stage_started", data: { stage: "judge", iteration: 1 } },
      {
        timestamp: 20.5,
        stage: "judge",
        iteration: 1,
        prompt_tokens: 5,
        completion_tokens: 3,
        latency_ms: 500,
      },
      {
        timestamp: 21,
        event: "stage_done",
        data: {
          stage: "judge",
          iteration: 1,
          prompt_tokens: 5,
          completion_tokens: 3,
        },
      },
      { timestamp: 21.5, event: "stage_started", stage: "chat" },
      { timestamp: 21.5, event: "stage_done", stage: "chat" },
      { timestamp: 22, event: "stage_done", stage: "optimizer" },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith("/trace")
                ? trace
                : {
                    status: "running",
                    agent_name: "Test Policy Agent",
                    budget_tokens: 75000,
                    max_rounds: 1,
                    review_requirements: false,
                    intake_source: "user",
                    intake_question_count: 1,
                  },
            ),
            { status: 200 },
          ),
        ),
      ),
    );
    renderBuild();

    await waitFor(() =>
      expect(screen.getByRole("progressbar", { name: /token usage/i })).toHaveAttribute(
        "aria-valuenow",
        "36",
      ),
    );
    expect(screen.getByRole("progressbar", { name: /token usage/i })).toHaveAttribute(
      "aria-valuemax",
      "75000",
    );
    expect(
      await screen.findByText("Checkpoint skipped. Human review is disabled for this run."),
    ).toBeInTheDocument();
    expect(
      screen.getByText("Interactive intake: 1 clarifying question answered by the user."),
    ).toBeInTheDocument();
    expect(await screen.findByText("Agent: Test Policy Agent")).toBeInTheDocument();
    expect(screen.getByText("1.3s")).toBeInTheDocument();
    expect(screen.getByText("MODEL TIME (SUM OF CALLS)")).toBeInTheDocument();
    expect(screen.queryByText("chat")).not.toBeInTheDocument();
    expect(screen.getByText("optimizer")).toBeInTheDocument();
    expect(screen.getByText("optimizer").parentElement).toHaveTextContent(/12\.0s · 20 tokens/);
    expect(screen.getByText("judge").parentElement).toHaveTextContent(/2\.0s · 16 tokens/);
  });

  it("clears a replayed stage error when a retry starts", async () => {
    let status = "failed";
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith("/trace")
                ? []
                : {
                    status,
                    failed_stage: status === "failed" ? "eval_generator" : null,
                    failed_reason: status === "failed" ? "Previous stage error." : null,
                    stages: [],
                  },
            ),
            { status: 200 },
          ),
        ),
      ),
    );
    renderBuild();
    expect(await screen.findByText("Previous stage error.")).toBeInTheDocument();

    await act(async () => {
      latestEventSource?.emit("stage_failed", {
        stage: "eval_generator",
        error: "Previous stage error.",
      });
    });
    expect(await screen.findByText("Stage eval_generator Failed")).toBeInTheDocument();

    status = "running";
    await act(async () => {
      latestEventSource?.emit("stage_started", { stage: "eval_generator" });
    });

    await waitFor(() =>
      expect(screen.queryByText("Stage eval_generator Failed")).not.toBeInTheDocument(),
    );
  });

  it("shows auto-mode assumptions from the persisted requirements", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        const payload = url.endsWith("/requirements")
          ? { assumptions: ["The policies are current."] }
          : url.endsWith("/trace")
            ? []
            : {
                status: "completed",
                stages: [{ name: "intake", status: "done" }],
                budget_tokens: 75000,
                max_rounds: 1,
                review_requirements: false,
                intake_source: "auto_default",
                intake_question_count: 0,
              };
        return Promise.resolve(new Response(JSON.stringify(payload), { status: 200 }));
      }),
    );
    renderBuild();

    expect(
      await screen.findByText("Auto mode: no questions asked. Assumptions recorded below."),
    ).toBeInTheDocument();
    expect(
      await screen.findByText("Checkpoint skipped. Human review is disabled for this run."),
    ).toBeInTheDocument();
    expect(await screen.findByText("The policies are current.")).toBeInTheDocument();
    expect(
      screen.queryByText("No intake interview transcript was recorded for this run."),
    ).not.toBeInTheDocument();
  });

  it("uses the persisted auto-default source and question count", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        const payload = url.endsWith("/trace")
          ? []
          : url.endsWith("/requirements")
            ? { assumptions: ["The default answers were applied."] }
            : {
                status: "running",
                stages: [{ name: "intake", status: "done" }],
                budget_tokens: 75000,
                max_rounds: 1,
                review_requirements: true,
                intake_source: "auto_default",
                intake_question_count: 2,
              };
        return Promise.resolve(new Response(JSON.stringify(payload), { status: 200 }));
      }),
    );
    renderBuild();

    expect(
      await screen.findByText("Auto mode: defaults used for 2 clarifying questions."),
    ).toBeInTheDocument();
    expect(
      await screen.findByText(
        "Human review enabled. Review synthesized topics before agent generation.",
      ),
    ).toBeInTheDocument();
  });

  it("opens cancel confirmation modal when cancel button is clicked", async () => {
    const user = userEvent.setup();
    renderBuild();
    const cancelBtn = screen.getByRole("button", { name: /cancel build/i });
    await user.click(cancelBtn);
    expect(screen.getByRole("dialog", { name: /confirm build cancellation/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /confirm abort/i })).toBeInTheDocument();
  });

  it("does not claim human approval before a checkpoint is paused", () => {
    renderBuild();
    expect(screen.queryByRole("button", { name: /approve/i })).not.toBeInTheDocument();
    expect(screen.queryByText(/requirements approved by human reviewer/i)).not.toBeInTheDocument();
  });
});
