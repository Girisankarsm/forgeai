import { render, screen } from "@testing-library/react";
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
