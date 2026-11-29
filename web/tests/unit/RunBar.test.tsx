import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { RunProvider } from "@/context/RunContext";
import Shell from "@/Shell";

class MockEventSource {
  constructor(_url: string) {}

  addEventListener() {}

  close() {}
}

class MemoryStorage implements Storage {
  private values: Record<string, string> = {};

  get length() {
    return Object.keys(this.values).length;
  }

  clear() {
    this.values = {};
  }

  getItem(key: string) {
    return this.values[key] ?? null;
  }

  key(index: number) {
    return Object.keys(this.values)[index] ?? null;
  }

  removeItem(key: string) {
    delete this.values[key];
  }

  setItem(key: string, value: string) {
    this.values[key] = String(value);
  }
}

describe("RunBar", () => {
  beforeEach(() => {
    Object.defineProperty(window, "localStorage", {
      configurable: true,
      value: new MemoryStorage(),
    });
    Object.defineProperty(window, "sessionStorage", {
      configurable: true,
      value: new MemoryStorage(),
    });
    window.localStorage.clear();
    window.sessionStorage.clear();
    window.localStorage.setItem(
      "forge.activeRun",
      JSON.stringify({ runId: "run_queued_stale", openedAt: 1 }),
    );
    window.localStorage.setItem(
      "forge.pinnedRuns",
      JSON.stringify([
        { runId: "run_queued_stale", status: "queued", openedAt: 1 },
        { runId: "run_other", status: "completed", openedAt: 2 },
      ]),
    );
    window.sessionStorage.setItem("forgeai.pendingIntakeRun", "run_queued_stale");
    vi.stubGlobal("EventSource", MockEventSource);
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve(
          new Response(JSON.stringify({ status: "queued" }), { status: 200 }),
        ),
      ),
    );
  });

  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("closes a stale queued run, clears its stored state, and navigates to Brief", async () => {
    const user = userEvent.setup();
    render(
      <MemoryRouter initialEntries={["/build/run_queued_stale"]}>
        <RunProvider>
          <Shell>
            <Routes>
              <Route path="/build/:runId" element={<div />} />
              <Route path="/brief" element={<h1>Brief page</h1>} />
            </Routes>
          </Shell>
        </RunProvider>
      </MemoryRouter>,
    );

    await user.click(await screen.findByRole("button", { name: "Close active run" }));

    expect(await screen.findByRole("heading", { name: "Brief page" })).toBeInTheDocument();
    await waitFor(() => {
      expect(window.localStorage.getItem("forge.activeRun")).toBeNull();
    });
    expect(JSON.parse(window.localStorage.getItem("forge.pinnedRuns") || "[]")).toEqual([
      expect.objectContaining({ runId: "run_other" }),
    ]);
    expect(window.sessionStorage.getItem("forgeai.pendingIntakeRun")).toBeNull();
  });

  it("closes a running run without a cancellation confirmation", async () => {
    const user = userEvent.setup();
    vi.stubGlobal(
      "fetch",
      vi.fn(() =>
        Promise.resolve(
          new Response(JSON.stringify({ status: "running" }), { status: 200 }),
        ),
      ),
    );
    render(
      <MemoryRouter initialEntries={["/build/run_queued_stale"]}>
        <RunProvider>
          <Shell>
            <Routes>
              <Route path="/build/:runId" element={<div />} />
              <Route path="/brief" element={<h1>Brief page</h1>} />
            </Routes>
          </Shell>
        </RunProvider>
      </MemoryRouter>,
    );

    await user.click(await screen.findByRole("button", { name: "Close active run" }));

    expect(await screen.findByRole("heading", { name: "Brief page" })).toBeInTheDocument();
    expect(screen.queryByText("Close active run?")).not.toBeInTheDocument();
  });
});
