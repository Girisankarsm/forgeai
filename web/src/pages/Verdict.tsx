import { useEffect, useState } from "react";
import { useParams, Link } from "react-router-dom";
import Tag from "@/ui/Tag";
import LedgerRow from "@/ui/LedgerRow";
import SlideOver from "@/ui/SlideOver";
import ScoreBars from "@/ui/ScoreBars";
import {
  formatPercentage,
  passRateFromCounts,
} from "@/ui/scoreFormatting";
import Button from "@/ui/Button";
import SourceBadge from "@/ui/SourceBadge";
import { API_BASE } from "@/api/client";
import {
  fetchJson,
  isJsonObject,
  jsonArray,
  jsonBoolean,
  jsonNumber,
  jsonString,
} from "@/api/json";

interface FailureCase {
  id: string;
  question: string;
  category: string;
  likelyCause: string;
  expectedFacts: string[];
  sourceDoc: string;
  actualAnswer: string;
  retrievedChunks: { file: string; text: string; isGold: boolean }[];
  judgeVerdict: string;
  judgeConfidence: number;
  needsReview: boolean;
  rawJudgeOutput: string;
}

interface ScoreIteration {
  iteration: number;
  score_mean: number;
  score_ci_low: number;
  score_ci_high: number;
  n_cases: number;
  n_passed: number;
  pass_rate: number;
  n_failing: number;
  judge_agreement: number;
  per_category: Record<string, number>;
}

interface ScorecardData {
  run_id: string;
  final_score: number;
  iterations: ScoreIteration[];
  case_results: Record<string, unknown>[];
  judge_unavailable_count: number;
  optimizer_status: { stop_reason: string; rounds_run: number };
  eval_set_summary: {
    total_cases: number;
    type_distribution: Record<string, number>;
  };
  eval_stats: { warning: string };
}

function stringList(value: unknown): string[] {
  return jsonArray(value).filter((item): item is string => typeof item === "string");
}

function parseScorecard(value: unknown): ScorecardData | null {
  if (!isJsonObject(value) || typeof value.final_score !== "number") return null;
  const iterations = jsonArray(value.iterations).flatMap((raw): ScoreIteration[] => {
    if (!isJsonObject(raw)) return [];
    const categoryCounts = isJsonObject(raw.per_category) ? raw.per_category : {};
    return [
      {
        iteration: jsonNumber(raw.iteration),
        score_mean: jsonNumber(raw.score_mean),
        score_ci_low: jsonNumber(raw.score_ci_low),
        score_ci_high: jsonNumber(raw.score_ci_high),
        n_cases: jsonNumber(raw.n_cases),
        n_passed: jsonNumber(raw.n_passed),
        pass_rate: jsonNumber(raw.pass_rate),
        n_failing: jsonNumber(raw.n_failing),
        judge_agreement: jsonNumber(raw.judge_agreement),
        per_category: Object.fromEntries(
          Object.entries(categoryCounts).flatMap(([key, count]) =>
            typeof count === "number" ? [[key, count]] : [],
          ),
        ),
      },
    ];
  });
  const optimizerStatus = isJsonObject(value.optimizer_status) ? value.optimizer_status : {};
  const evalSetSummary = isJsonObject(value.eval_set_summary) ? value.eval_set_summary : {};
  const rawDistribution = isJsonObject(evalSetSummary.type_distribution)
    ? evalSetSummary.type_distribution
    : {};
  const evalStats = isJsonObject(value.eval_stats) ? value.eval_stats : {};
  return {
    run_id: jsonString(value.run_id),
    final_score: value.final_score,
    iterations,
    case_results: jsonArray(value.case_results).filter(isJsonObject),
    judge_unavailable_count: jsonNumber(value.judge_unavailable_count),
    optimizer_status: {
      stop_reason: jsonString(optimizerStatus.stop_reason),
      rounds_run: jsonNumber(optimizerStatus.rounds_run),
    },
    eval_set_summary: {
      total_cases: jsonNumber(evalSetSummary.total_cases),
      type_distribution: Object.fromEntries(
        Object.entries(rawDistribution).flatMap(([key, count]) =>
          typeof count === "number" ? [[key, count]] : [],
        ),
      ),
    },
    eval_stats: { warning: jsonString(evalStats.warning) },
  };
}

function toFailureCase(raw: Record<string, unknown>): FailureCase | null {
  if (raw.passed === true || raw.judge_unavailable === true) return null;
  const checks = jsonArray(raw.checks).filter(isJsonObject);
  const rubric = isJsonObject(raw.rubric_meta) ? raw.rubric_meta : {};
  const chunkResults = jsonArray(raw.retrieved_chunks).flatMap((chunk) => {
    if (!isJsonObject(chunk)) return [];
    return [
      {
        file: jsonString(chunk.source_file, jsonString(chunk.file, "document")),
        text: jsonString(chunk.text),
        isGold: chunk.is_gold === true,
      },
    ];
  });
  return {
    id: jsonString(raw.case_id, "unknown-case"),
    question: jsonString(raw.question, `Evaluation Case ${jsonString(raw.case_id)}`),
    category: jsonString(raw.failure_category, "other"),
    likelyCause:
      checks
        .map((check) => jsonString(check.reason))
        .filter(Boolean)
        .join("; ") || "Failed validation gates",
    expectedFacts: stringList(raw.expected_facts),
    sourceDoc: jsonString(raw.source_doc, "documentation"),
    actualAnswer: jsonString(raw.actual_answer),
    retrievedChunks: chunkResults,
    judgeVerdict: jsonString(raw.judge_verdict, "Unresolved failure"),
    judgeConfidence: jsonNumber(raw.judge_confidence, 1),
    needsReview: jsonBoolean(raw.needs_human_review),
    rawJudgeOutput: JSON.stringify(rubric.raw_output ?? ""),
  };
}

export default function Verdict() {
  const { runId } = useParams<{ runId: string }>();
  const [loading, setLoading] = useState<boolean>(true);
  const [scorecard, setScorecard] = useState<ScorecardData | null>(null);
  const [runInfo, setRunInfo] = useState<{
    status?: string;
    failed_stage?: string;
    failed_reason_code?: string;
    failed_reason?: string;
    warn?: boolean;
  } | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);
  const [failures, setFailures] = useState<FailureCase[]>([]);
  const [filterCategory, setFilterCategory] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCase, setSelectedCase] = useState<FailureCase | null>(null);

  useEffect(() => {
    if (!runId) {
      setLoading(false);
      return;
    }

    setLoading(true);
    // Fetch run status to know if the run failed or completed_with_warnings
    fetchJson(`${API_BASE}/runs/${runId}`)
      .then((data) => {
        if (isJsonObject(data)) {
          setRunInfo({
            status: jsonString(data.status),
            failed_stage: jsonString(data.failed_stage),
            failed_reason_code: jsonString(data.failed_reason_code),
            failed_reason: jsonString(data.failed_reason),
            warn: jsonBoolean(isJsonObject(data.state) ? data.state.warn : undefined),
          });
        }
      })
      .catch(() => {});

    fetchJson(`${API_BASE}/runs/${runId}/scorecard`)
      .then((data) => {
        const parsed = parseScorecard(data);
        if (!parsed) throw new Error("The scorecard data is invalid.");
        setScorecard(parsed);
        setFailures(
          parsed.case_results
            .map(toFailureCase)
            .filter((item): item is FailureCase => item !== null),
        );
      })
      .catch((error: unknown) => {
        console.warn("Could not load scorecard:", error);
        setScorecard(null);
        setFailures([]);
      })
      .finally(() => setLoading(false));
  }, [runId]);

  if (!runId) {
    return (
      <div className="flex flex-col items-center justify-center py-20 gap-4 text-center">
        <SourceBadge source="empty" />
        <h2 className="font-display font-bold text-24 uppercase text-ink">No Run Selected</h2>
        <p className="text-14 font-mono text-ink-soft max-w-md">
          Please select a run from the Archive or launch a new build to view its verdict.
        </p>
        <Link to="/archive">
          <Button variant="primary">Go to Archive ↵</Button>
        </Link>
      </div>
    );
  }

  if (loading) {
    return (
      <div className="py-20 text-center flex flex-col items-center gap-4">
        <SourceBadge source="loading" runId={runId} />
        <p className="font-mono text-14 text-ink-soft animate-pulse">Reading scorecard.json from disk...</p>
      </div>
    );
  }

  if (!scorecard) {
    if (runInfo?.status === "failed") {
      const failedStage = runInfo.failed_stage;
      return (
        <div className="flex flex-col items-center justify-center py-20 gap-4 text-center max-w-xl mx-auto">
          <SourceBadge source="empty" runId={runId} />
          <h2 className="font-display font-black text-24 uppercase text-red-600">
            Build Failed — Stage: {failedStage || "Unknown"}
          </h2>
          <div className="p-4 border-2 border-red-600 bg-red-50 text-red-900 font-mono text-12 text-left w-full whitespace-pre-wrap">
            <strong className="block">Reason code: {runInfo.failed_reason_code || "stage_failed"}</strong>
            {runInfo.failed_reason || "A pipeline stage encountered an error."}
          </div>
          {retryError && (
            <p className="font-mono text-12 text-red-600">{retryError}</p>
          )}
          <div className="flex gap-3">
            <Button
              variant="primary"
              disabled={retrying}
              onClick={() => {
                if (!runId || retrying) return;
                setRetrying(true);
                setRetryError(null);
                const url = `${API_BASE}/runs/${runId}/retry${failedStage ? `?from_stage=${encodeURIComponent(failedStage)}` : ""}`;
                fetch(url, { method: "POST" })
                  .then((r) => {
                    if (!r.ok) throw new Error("Retry request failed");
                    window.location.href = `/build/${runId}`;
                  })
                  .catch((err: unknown) => {
                    setRetryError(err instanceof Error ? err.message : "Retry failed");
                    setRetrying(false);
                  });
              }}
            >
              {retrying ? "Retrying..." : `Retry from ${failedStage || "failed stage"}`}
            </Button>
            <Link to={`/build/${runId}`}>
              <Button variant="secondary">View Build Stream</Button>
            </Link>
          </div>
        </div>
      );
    }

    if (runInfo?.status === "cancelled" || runInfo?.status === "interrupted") {
      return (
        <div className="flex flex-col items-center justify-center py-20 gap-4 text-center">
          <SourceBadge source="empty" runId={runId} />
          <h2 className="font-display font-bold text-24 uppercase text-ink">
            Run {runInfo.status}
          </h2>
          <p className="font-mono text-14 text-ink-soft">
            This run did not complete evaluation.
          </p>
        </div>
      );
    }

    return (
      <div className="flex flex-col items-center justify-center py-20 gap-4 text-center">
        <SourceBadge source="empty" runId={runId} />
        <h2 className="font-display font-bold text-24 uppercase text-ink">Scorecard Not Available</h2>
        <p className="text-14 font-mono text-ink-soft max-w-md">
          Run <span className="font-bold">{runId}</span> is still in progress or did not complete evaluation.
        </p>
        <Link to={`/build/${runId}`}>
          <Button variant="secondary">View Build Stream</Button>
        </Link>
      </div>
    );
  }

  const lastIter = scorecard.iterations?.[scorecard.iterations.length - 1];
  const totalCases = lastIter?.n_cases ?? 0;
  const passRate = passRateFromCounts(lastIter?.n_passed ?? 0, totalCases);
  const evalCaseCount = scorecard.eval_set_summary.total_cases || totalCases;
  const failingCases = lastIter?.n_failing ?? failures.length;

  // Always include V0 (baseline, iteration=0 or the first entry) and all subsequent iterations.
  // If the optimizer never ran (only 1 iteration), still label it "v0 (baseline)".
  const rawIters = scorecard.iterations || [];
  const barEntries = rawIters.map((it, idx) => ({
    label: idx === 0 ? "v0" : `v${it.iteration}`,
    score: passRateFromCounts(it.n_passed, it.n_cases),
    passRate: passRateFromCounts(it.n_passed, it.n_cases),
    ciLow: it.score_ci_low,
    ciHigh: it.score_ci_high,
    isFinal: idx === rawIters.length - 1,
  }));
  const noOptimizerRan = rawIters.length <= 1;
  const noOptimizerReason =
    scorecard.optimizer_status.stop_reason || "The optimizer stopped before producing a patch.";

  const isSuspiciouslyPerfect = passRate >= 0.95;
  const isSmallEvalSet = evalCaseCount < 20;
  const hasOutOfScopeCases =
    scorecard.eval_set_summary.type_distribution.out_of_scope > 0;

  const filteredFailures = failures.filter((f) => {
    const matchesCat = filterCategory === "all" || f.category === filterCategory;
    const matchesSearch =
      f.question.toLowerCase().includes(searchQuery.toLowerCase()) ||
      f.id.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesCat && matchesSearch;
  });

  return (
    <div className="flex flex-col gap-12 py-4">
      {runInfo?.status === "failed" && (
        <section
          role="alert"
          className="border-2 border-red-600 bg-red-50 p-4 font-mono text-12 text-red-900"
        >
          <strong className="block uppercase">
            Failed at {runInfo.failed_stage || "unknown stage"} ·{" "}
            {runInfo.failed_reason_code || "stage_failed"}
          </strong>
          <p className="mt-2 whitespace-pre-wrap">
            {runInfo.failed_reason || "A pipeline stage encountered an error."}
          </p>
        </section>
      )}
      {/* Top Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-ink pb-6">
        <div className="flex items-center gap-3">
          <SourceBadge source="live" runId={runId} />
          <Tag label={`${scorecard.iterations?.length || 1} Iteration(s)`} variant="outline" />
          <span className="font-mono text-12 uppercase tracking-wider text-ink-soft">
            Live Scorecard
          </span>
        </div>
        <div className="flex gap-2">
          <Link to={`/diffs/${runId}`}>
            <Button size="sm" variant="secondary">Inspect Diffs</Button>
          </Link>
          <Link to={`/talk/${runId}`}>
            <Button size="sm" variant="primary">Talk to It</Button>
          </Link>
        </div>
      </div>

      {/* Hero Accuracy Section */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-center border-b-2 border-ink pb-12">
        <div className="verdict-score-column lg:col-span-5 flex flex-col">
          <span className="verdict-score-headline font-display font-black text-ink leading-none select-none tracking-tighter">
            {formatPercentage(passRate)}
          </span>
          <span className="font-mono font-bold text-14 uppercase tracking-wider text-ink mt-2">
            Pass rate on grounded test suite
          </span>
          <p className="font-mono text-12 text-ink-soft mt-2">
            Mean case score: {formatPercentage(lastIter?.score_mean ?? 0)}
          </p>
        </div>

        <div className="lg:col-span-7 flex flex-col gap-6 pl-0 lg:pl-8 border-t-2 lg:border-t-0 lg:border-l-2 border-ink pt-6 lg:pt-0">
          <div>
            <h2 className="font-display font-bold text-20 uppercase text-ink mb-1">
              Optimization Progression
            </h2>
            <p className="text-13 font-mono text-ink-soft">
              Pass rate with the Wilson 95% interval; mean case score is secondary.
            </p>
          </div>
          <ScoreBars entries={barEntries} />
          <div className="border-t border-ink pt-3 font-mono text-11 text-ink-soft">
            Eval set: {evalCaseCount} cases (
            {Object.entries(scorecard.eval_set_summary.type_distribution)
              .map(([type, count]) => `${type}: ${count}`)
              .join(", ") || "type breakdown unavailable"}
            ); {totalCases} judgeable.
            {" "}Judge agreement (Pearson r): {lastIter?.judge_agreement.toFixed(3) ?? "unavailable"}.
            {hasOutOfScopeCases && (
              <span> Not reliable: refusal cases skip the rubric.</span>
            )}
          </div>
          {scorecard.eval_stats.warning && (
            <p role="status" className="border-2 border-ink p-3 font-mono text-12 text-ink">
              Eval-set quota warning: {scorecard.eval_stats.warning}
            </p>
          )}
          {noOptimizerRan && (
            <p className="font-mono text-13 text-ink-soft border-2 border-ink p-3">
              ⚙ No optimizer patch was run — {noOptimizerReason.replaceAll("_", " ")}.
            </p>
          )}
          {scorecard.judge_unavailable_count > 0 && (
            <p role="status" className="font-mono text-13 text-ink-soft border-2 border-ink p-3">
              Judge unavailable for {scorecard.judge_unavailable_count} case(s); excluded from scoring.
            </p>
          )}
        </div>
      </div>

      {/* Suspiciously-perfect warning */}
      {isSuspiciouslyPerfect && (
        <div className="border-2 border-amber-600 bg-amber-50 p-4 font-mono text-13 text-amber-900 flex flex-col gap-1">
          <span className="font-bold uppercase tracking-widest">⚠ Suspiciously Perfect</span>
          <span>
            suspiciously perfect: eval set small or easy — pass rate ={" "}
            {formatPercentage(passRate)} with n = {evalCaseCount} evaluation cases ({totalCases} judgeable).
            Eval set may be too small or too easy. Add more diverse, adversarial,
            and multi-document cases before treating this as a trustworthy result.
          </span>
        </div>
      )}
      {isSmallEvalSet && (
        <div role="status" className="border-2 border-ink bg-paper p-4 font-mono text-13 text-ink">
          <span className="font-bold uppercase tracking-widest">Eval Set Small</span>
          <span className="block mt-1">Only {evalCaseCount} evaluation cases; interpret results cautiously.</span>
        </div>
      )}

      {/* Failure Ledger Section */}
      <div className="flex flex-col gap-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h2 className="font-display font-bold text-20 uppercase text-ink">
              Failure Ledger ({failingCases} of {totalCases} Cases)
            </h2>
            <p className="text-13 font-mono text-ink-soft">
              Failure categories from the optimizer classification recorded for this run.
            </p>
          </div>

          <div className="flex items-center gap-2">
            <input
              type="text"
              placeholder="Search failures..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              aria-label="Search failure cases"
              className="px-3 py-2 border-2 border-ink bg-surface font-mono text-12 text-ink focus:outline-none"
            />
            <select
              value={filterCategory}
              onChange={(e) => setFilterCategory(e.target.value)}
              aria-label="Filter by failure category"
              className="px-3 py-2 border-2 border-ink bg-surface font-mono text-12 text-ink"
            >
              <option value="all">All Categories</option>
              <option value="retrieval_miss">Retrieval Miss</option>
              <option value="prompt_defect">Prompt Defect</option>
              <option value="hallucination">Hallucination</option>
              <option value="wrong_refusal">Wrong Refusal</option>
              <option value="tool_error">Tool Error</option>
              <option value="other">Other</option>
            </select>
          </div>
        </div>

        {/* Rows */}
        <div className="border-t-2 border-b-2 border-ink flex flex-col">
          {filteredFailures.length === 0 ? (
            <div className="py-8 text-center font-mono text-14 text-ink-soft">
              {failures.length === 0 ? "Zero failures in this evaluation suite." : "No matching failures found."}
            </div>
          ) : (
            filteredFailures.map((caseItem) => (
              <LedgerRow key={caseItem.id} className="px-4 py-4 justify-between">
                <div className="flex items-center gap-4 truncate">
                  <span className="font-bold text-ink-soft w-20 shrink-0">{caseItem.id}</span>
                  <Tag label={caseItem.category.replace("_", " ")} variant="outline" />
                  <span className="truncate text-ink font-bold">{caseItem.question}</span>
                </div>
                <div className="flex items-center gap-4 shrink-0">
                  <Button size="sm" variant="secondary" onClick={() => setSelectedCase(caseItem)}>
                    Open Case
                  </Button>
                </div>
              </LedgerRow>
            ))
          )}
        </div>
      </div>

      {/* Case Slide-over */}
      <SlideOver
        open={selectedCase !== null}
        onClose={() => setSelectedCase(null)}
        title={selectedCase ? `Case Drilldown: ${selectedCase.id}` : "Case Drilldown"}
      >
        {selectedCase && (
          <div className="flex flex-col gap-6">
            <div>
              <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">Question</span>
              <p className="font-mono text-14 font-bold text-ink mt-1">{selectedCase.question}</p>
            </div>
            <div>
              <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">Actual Answer</span>
              <div className="p-3 bg-surface border border-ink mt-1 font-mono text-13 text-ink">
                {selectedCase.actualAnswer || "None"}
              </div>
            </div>
            <div>
              <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">Judge Reason</span>
              <p className="font-mono text-13 text-ink mt-1">{selectedCase.likelyCause}</p>
            </div>
            <details className="border border-ink p-3">
              <summary className="font-mono text-11 uppercase tracking-widest cursor-pointer">
                Raw judge output
              </summary>
              <pre className="mt-2 overflow-auto whitespace-pre-wrap font-mono text-11">
                {selectedCase.rawJudgeOutput || "No raw judge output was recorded."}
              </pre>
            </details>
          </div>
        )}
      </SlideOver>
    </div>
  );
}
