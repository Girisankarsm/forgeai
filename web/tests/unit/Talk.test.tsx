import { render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Talk from "@/pages/Talk";

describe("05 Talk Page", () => {
  it("renders empty state when no agent is loaded", () => {
    render(
      <MemoryRouter initialEntries={["/talk"]}>
        <Routes>
          <Route path="/talk" element={<Talk />} />
        </Routes>
      </MemoryRouter>
    );
    expect(screen.getByText(/no agent loaded/i)).toBeInTheDocument();
  });

  it("renders live chat interface when run is loaded", () => {
    render(
      <MemoryRouter initialEntries={["/talk/run_test_123"]}>
        <Routes>
          <Route path="/talk/:runId" element={<Talk />} />
        </Routes>
      </MemoryRouter>
    );
    expect(screen.getByText(/05 \/ talk to it/i)).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: /message input/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /send message/i })).toBeDisabled();
  });
});
