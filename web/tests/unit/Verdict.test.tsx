import { render, screen } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import Verdict from "@/pages/Verdict";

describe("03 Verdict Page", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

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

  it("uses the pass rate for the headline and shows the mean and run warnings", async () => {
    const scorecard = {
      run_id: "run_test_123",
      final_score: 0.933102225349176,
      iterations: [
        {
          iteration: 0,
          score_mean: 0.933102225349176,
          score_ci_low: 0.6395811352592431,
          score_ci_high: 0.9476312541037835,
          n_cases: 20,
          n_passed: 17,
          pass_rate: 0.85,
          n_failing: 3,
          judge_agreement: 0.2359,
          per_category: {},
        },
      ],
      case_results: [],
      judge_unavailable_count: 0,
      optimizer_status: { stop_reason: "completed", rounds_run: 0 },
      eval_set_summary: {
        total_cases: 24,
        type_distribution: { answerable: 17, out_of_scope: 6, edge: 1 },
      },
      eval_stats: {
        warning: "edge 1/6, two_document 0/3, ambiguous 0/2",
      },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith("/scorecard")
                ? scorecard
                : { status: "completed" },
            ),
            { status: 200 },
          ),
        ),
      ),
    );
    render(
      <MemoryRouter initialEntries={["/verdict/run_test_123"]}>
        <Routes>
          <Route path="/verdict/:runId" element={<Verdict />} />
        </Routes>
      </MemoryRouter>,
    );

    const passRateLabel = await screen.findByText("Pass rate on grounded test suite");
    expect(passRateLabel.previousElementSibling).toHaveTextContent("85.0%");
    expect(screen.getByText(/Mean case score: 93.3%/)).toBeInTheDocument();
    expect(
      screen.getByText(/95% Wilson CI \[64.0%, 94.8%\]/),
    ).toBeInTheDocument();
    expect(screen.getByText(/Judge agreement \(Pearson r\): 0.236/)).toBeInTheDocument();
    expect(
      screen.getByText(/Eval-set quota warning: edge 1\/6, two_document 0\/3, ambiguous 0\/2/),
    ).toBeInTheDocument();
    expect(screen.queryByText(/93\.3102225349176/)).not.toBeInTheDocument();
  });

  it("shows real failure categories and warning thresholds", async () => {
    const scorecard = {
      run_id: "run_category",
      final_score: 0.5882,
      iterations: [
        {
          iteration: 0,
          score_mean: 0.5882,
          score_ci_low: 0.4,
          score_ci_high: 0.7,
          n_cases: 17,
          n_passed: 10,
          pass_rate: 0.5882,
          n_failing: 7,
          judge_agreement: 0.966,
          per_category: { hallucination: 7 },
        },
      ],
      case_results: [
        {
          case_id: "case-014",
          passed: false,
          judge_unavailable: false,
          failure_category: "hallucination",
          question: "Relocation allowance",
        },
      ],
      judge_unavailable_count: 0,
      optimizer_status: { stop_reason: "completed", rounds_run: 2 },
      eval_set_summary: {
        total_cases: 17,
        type_distribution: { answerable: 10, out_of_scope: 6, edge: 1 },
      },
      eval_stats: { warning: "" },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith("/scorecard")
                ? scorecard
                : { status: "completed_with_warnings" },
            ),
            { status: 200 },
          ),
        ),
      ),
    );
    render(
      <MemoryRouter initialEntries={["/verdict/run_category"]}>
        <Routes>
          <Route path="/verdict/:runId" element={<Verdict />} />
        </Routes>
      </MemoryRouter>,
    );

    expect(await screen.findByText("Hallucination")).toBeInTheDocument();
    expect(
      screen.getByText(/Not reliable: refusal cases skip the rubric/i),
    ).toBeInTheDocument();
    expect(screen.getByText("Eval Set Small")).toBeInTheDocument();
    expect(screen.queryByText("Suspiciously Perfect")).not.toBeInTheDocument();
  });

  it("shows suspiciously perfect only at 95 percent or above", async () => {
    const scorecard = {
      run_id: "run_perfect",
      final_score: 0.96,
      iterations: [
        {
          iteration: 0,
          score_mean: 0.96,
          score_ci_low: 0.9,
          score_ci_high: 1,
          n_cases: 25,
          n_passed: 24,
          pass_rate: 0.96,
          n_failing: 1,
          judge_agreement: 1,
          per_category: {},
        },
      ],
      case_results: [],
      judge_unavailable_count: 0,
      optimizer_status: { stop_reason: "completed", rounds_run: 0 },
      eval_set_summary: {
        total_cases: 25,
        type_distribution: { answerable: 24, out_of_scope: 1, edge: 0 },
      },
      eval_stats: { warning: "" },
    };
    vi.stubGlobal(
      "fetch",
      vi.fn((input: RequestInfo | URL) =>
        Promise.resolve(
          new Response(
            JSON.stringify(
              String(input).endsWith("/scorecard")
                ? scorecard
                : { status: "completed" },
            ),
            { status: 200 },
          ),
        ),
      ),
    );
    render(
      <MemoryRouter initialEntries={["/verdict/run_perfect"]}>
        <Routes>
          <Route path="/verdict/:runId" element={<Verdict />} />
        </Routes>
      </MemoryRouter>,
    );

    expect((await screen.findAllByText(/Suspiciously Perfect/i)).length).toBeGreaterThan(0);
  });
});
