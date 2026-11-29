import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import Archive from "@/pages/Archive";

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("06 Archive Page", () => {
  it("renders archive vault header", () => {
    render(
      <MemoryRouter>
        <Archive />
      </MemoryRouter>
    );
    expect(screen.getByText(/archive \/\/ run vault/i)).toBeInTheDocument();
  });

  it("shows search filter input", () => {
    render(
      <MemoryRouter>
        <Archive />
      </MemoryRouter>
    );
    expect(screen.getByPlaceholderText(/filter by run id or brief/i)).toBeInTheDocument();
  });

  it("renders persisted canonical statuses from the runs API", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn().mockResolvedValue({
        ok: true,
        json: () => [
          { id: "run_cancelled", status: "cancelled" },
          { id: "run_warning", status: "completed_with_warnings" },
        ],
      })
    );

    render(
      <MemoryRouter>
        <Archive />
      </MemoryRouter>
    );

    expect(await screen.findByText("CANCELLED")).toBeInTheDocument();
    expect(await screen.findByText("COMPLETED_WITH_WARNINGS")).toBeInTheDocument();
  });
});
