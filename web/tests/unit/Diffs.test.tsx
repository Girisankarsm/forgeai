import { render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Diffs from "@/pages/Diffs";

describe("04 Diffs Page", () => {
  it("renders empty state when no run is selected", () => {
    render(
      <MemoryRouter initialEntries={["/diffs"]}>
        <Routes>
          <Route path="/diffs" element={<Diffs />} />
        </Routes>
      </MemoryRouter>
    );
    expect(screen.getByText(/no run selected/i)).toBeInTheDocument();
  });

  it("shows loading state when reading changelog from disk", () => {
    render(
      <MemoryRouter initialEntries={["/diffs/run_test_123"]}>
        <Routes>
          <Route path="/diffs/:runId" element={<Diffs />} />
        </Routes>
      </MemoryRouter>
    );
    expect(screen.getByText(/loading optimizer change log/i)).toBeInTheDocument();
  });
});
