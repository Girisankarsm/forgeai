import { render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import Diffs from "@/pages/Diffs";

describe("04 Diffs Page", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });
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

  it("shows rolled-back iterations and no-patch real patch types", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith("/changelog")
                ? [
                    {
                      iteration: 1,
                      kept: false,
                      patches: [
                        {
                          op: "add_prompt_rule",
                          path: "system_prompt",
                          value: "Rule",
                          rationale: "Targeted rule",
                        },
                      ],
                      score_before: 0.588,
                      score_after: 0.588,
                      failure_ids_addressed: ["case-014"],
                    },
                    {
                      iteration: 2,
                      kept: false,
                      patches: [
                        {
                          op: "set_chunk_size",
                          path: "chunking.size",
                          value: 448,
                          rationale: "Chunk patch",
                        },
                      ],
                      score_before: 0.588,
                      score_after: 0.588,
                      failure_ids_addressed: ["case-014"],
                    },
                    {
                      iteration: 3,
                      kept: false,
                      patches: [],
                      score_before: 0.588,
                      score_after: 0.588,
                      failure_ids_addressed: [],
                    },
                  ]
                : { status: "completed_with_warnings" },
            ),
            { status: 200 },
          ),
        ),
      ),
    );
    render(
      <MemoryRouter initialEntries={["/diffs/run_diffs"]}>
        <Routes>
          <Route path="/diffs/:runId" element={<Diffs />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByText("add_prompt_rule")).toBeInTheDocument();
    expect(screen.getAllByText("ROLLED BACK")).toHaveLength(2);
    expect(screen.getByText("no patch")).toBeInTheDocument();
  });
});
