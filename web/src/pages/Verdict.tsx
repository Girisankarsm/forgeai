import React, { useEffect, useState } from "react";
import { useParams, Link } from "react-router-dom";
import Tag from "@/ui/Tag";
import LedgerRow from "@/ui/LedgerRow";
import SlideOver from "@/ui/SlideOver";
import ScoreBars from "@/ui/ScoreBars";
import Button from "@/ui/Button";
import SourceBadge from "@/ui/SourceBadge";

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
}

interface ScorecardData {
  run_id: string;
  final_score: number;
  iterations: {
    iteration: number;
    score_mean: number;
    score_ci_low: number;
    score_ci_high: number;
    n_cases: number;
    n_failing: number;
    judge_agreement: number;
    per_category: Record<string, number>;
  }[];
  case_results?: any[];
}

export default function Verdict() {
  const { runId } = useParams<{ runId: string }>();
  const [loading, setLoading] = useState<boolean>(true);
  const [scorecard, setScorecard] = useState<ScorecardData | null>(null);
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
    fetch(`http://localhost:8000/api/runs/${runId}/scorecard`)
      .then((res) => {
        if (!res.ok) throw new Error("Scorecard not found");
        return res.json();
      })
      .then((data) => {
        setScorecard(data);
        // Process actual case results from scorecard
        if (data.case_results) {
          const mappedFailures: FailureCase[] = data.case_results
            .filter((c: any) => !c.correct || !c.grounded || c.score < 0.7)
            .map((c: any) => ({
              id: c.case_id,
              question: c.question || `Evaluation Case ${c.case_id}`,
              category: c.failure_category || "other",
              likelyCause: c.reasons?.join("; ") || "Failed validation gates",
              expectedFacts: c.expected_facts || [],
              sourceDoc: c.source_doc || "documentation",
              actualAnswer: c.actual_answer || "",
              retrievedChunks: c.retrieved_chunks || [],
              judgeVerdict: c.judge_verdict || "Unresolved failure",
              judgeConfidence: c.judge_confidence || 1.0,
              needsReview: c.needs_human_review || false,
            }));
          setFailures(mappedFailures);
        }
      })
      .catch(() => {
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

  const finalScorePercent = Math.round((scorecard.final_score || 0) * 100);
  const lastIter = scorecard.iterations?.[scorecard.iterations.length - 1];
  const totalCases = lastIter?.n_cases ?? 0;
  const failingCases = lastIter?.n_failing ?? failures.length;

  const barEntries = (scorecard.iterations || []).map((it) => ({
    label: `v${it.iteration}`,
    score: it.score_mean,
    ciLow: it.score_ci_low,
    ciHigh: it.score_ci_high,
    isFinal: it.iteration === (scorecard.iterations.length - 1),
  }));

  const filteredFailures = failures.filter((f) => {
    const matchesCat = filterCategory === "all" || f.category === filterCategory;
    const matchesSearch =
      f.question.toLowerCase().includes(searchQuery.toLowerCase()) ||
      f.id.toLowerCase().includes(searchQuery.toLowerCase());
    return matchesCat && matchesSearch;
  });

  return (
    <div className="flex flex-col gap-12 py-4">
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
        <div className="lg:col-span-5 flex flex-col">
          <div className="flex items-baseline gap-2">
            <span className="font-display font-black text-240 text-ink leading-none select-none tracking-tighter">
              {finalScorePercent}
            </span>
            <span className="font-display font-black text-84 leading-none select-none text-ember">
              %
            </span>
          </div>
          <span className="font-mono font-bold text-14 uppercase tracking-wider text-ink mt-2">
            Final Accuracy on Grounded Test Suite
          </span>
        </div>

        <div className="lg:col-span-7 flex flex-col gap-6 pl-0 lg:pl-8 border-t-2 lg:border-t-0 lg:border-l-2 border-ink pt-6 lg:pt-0">
          <div>
            <h2 className="font-display font-bold text-20 uppercase text-ink mb-1">
              Optimization Progression
            </h2>
            <p className="text-13 font-mono text-ink-soft">
              Bootstrap 95% confidence intervals across optimizer iterations.
            </p>
          </div>
          <ScoreBars entries={barEntries} />
        </div>
      </div>

      {/* Failure Ledger Section */}
      <div className="flex flex-col gap-6">
        <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
          <div>
            <h2 className="font-display font-bold text-20 uppercase text-ink">
              Failure Ledger ({failingCases} of {totalCases} Cases)
            </h2>
            <p className="text-13 font-mono text-ink-soft">
              Categorized failure analysis directly from judge evaluations.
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
              <option value="tool_error">Tool Error</option>
              <option value="wrong_refusal">Wrong Refusal</option>
              <option value="hallucination">Hallucination</option>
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
          </div>
        )}
      </SlideOver>
    </div>
  );
}
