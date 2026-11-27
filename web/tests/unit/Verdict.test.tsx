import { render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Verdict from "@/pages/Verdict";

describe("03 Verdict Page", () => {
  it("renders empty state when no run is selected", () => {
    render(
      <MemoryRouter initialEntries={["/verdict"]}>
        <Routes>
          <Route path="/verdict" element={<Verdict />} />
        </Routes>
      </MemoryRouter>
    );
    expect(screen.getByText(/no run selected/i)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /go to archive/i })).toBeInTheDocument();
  });

  it("shows loading state when reading run from disk", () => {
    render(
      <MemoryRouter initialEntries={["/verdict/run_test_123"]}>
        <Routes>
          <Route path="/verdict/:runId" element={<Verdict />} />
        </Routes>
      </MemoryRouter>
    );
    expect(screen.getByText(/reading scorecard\.json from disk/i)).toBeInTheDocument();
  });
});
