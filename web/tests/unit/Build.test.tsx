import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import Build from "@/pages/Build";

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
    vi.stubGlobal(
      "EventSource",
      class {
        onopen: (() => void) | null = null;
        onerror: (() => void) | null = null;
        addEventListener() {}
        close() {}
      },
    );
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
      { timestamp: 22, event: "stage_done", stage: "optimizer" },
    ];
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith("/trace") ? trace : { status: "running" },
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
    expect(screen.getByText("1.3s")).toBeInTheDocument();
    expect(screen.getByText("optimizer")).toBeInTheDocument();
    expect(screen.getByText("optimizer").parentElement).toHaveTextContent(/12\.0s · 20 tokens/);
    expect(screen.getByText("judge").parentElement).toHaveTextContent(/2\.0s · 16 tokens/);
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
