import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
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

  it("hides unscored runs by default and formats scored pass rates to one decimal", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) => {
        const url = String(input);
        if (url.endsWith("/runs")) {
          return Promise.resolve(
            new Response(
              JSON.stringify([
                {
                  id: "run_scored",
                  status: "completed",
                  score: 0.588235,
                  date: "2026-11-30 10:00",
                },
                {
                  id: "run_unscored",
                  status: "queued",
                  score: 0,
                  date: "2026-11-30 09:00",
                },
              ]),
              { status: 200 },
            ),
          );
        }
        return Promise.resolve(
          new Response(null, { status: url.endsWith("run_unscored/scorecard") ? 404 : 200 }),
        );
      }),
    );
    const user = userEvent.setup();
    render(
      <MemoryRouter>
        <Archive />
      </MemoryRouter>,
    );

    expect(await screen.findByText("58.8%")).toBeInTheDocument();
    expect(screen.queryByText("run_unscored")).not.toBeInTheDocument();
    expect(screen.getByText(/1 unfinished hidden/)).toBeInTheDocument();

    await user.click(screen.getByLabelText("Show unfinished runs"));

    expect(await screen.findByText("Not scored")).toBeInTheDocument();
    expect(screen.getByText("run_unscored")).toBeInTheDocument();
  });
});
