import { useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import Button from "../ui/Button";
import LedgerRow from "../ui/LedgerRow";
import ScoreBars, { BarEntry } from "../ui/ScoreBars";
import SlideOver from "../ui/SlideOver";
import Tag from "../ui/Tag";

interface FailureCase {
  id: string;
  question: string;
  category: "retrieval_miss" | "prompt_defect" | "hallucination" | "wrong_refusal" | "tool_error";
  likelyCause: string;
  expectedFacts: string[];
  sourceDoc: string;
  sourceQuote: string;
  actualAnswer: string;
  retrievedChunks: { file: string; text: string; isGold: boolean }[];
  judgeVerdict: string;
  judgeConfidence: number;
  needsReview: boolean;
}

const SAMPLE_FAILURES: FailureCase[] = [
  {
    id: "case-012",
    question: "What is the reimbursement limit for overseas per-diem breakfast?",
    category: "retrieval_miss",
    likelyCause: "Gold chunk ranked #8, cutoff was top_k=5. Alpha favored dense match over exact terms.",
    expectedFacts: ["$35 per day maximum", "Itemized receipt required if exceeding standard rate"],
    sourceDoc: "travel_policy_v2.pdf",
    sourceQuote: "International per-diem breakfast cap is $35 per day.",
    actualAnswer: "The policy mentions general meal allowances but does not specify an exact dollar cap for overseas breakfast.",
    retrievedChunks: [
      { file: "travel_policy_v2.pdf", text: "Domestic breakfast is subsidized up to $20.", isGold: false },
      { file: "travel_policy_v2.pdf", text: "Meals during intercontinental travel qualify for per-diem.", isGold: false },
    ],
    judgeVerdict: "Incorrect — Agent stated cap was not specified, but document states $35 per day.",
    judgeConfidence: 0.94,
    needsReview: false,
  },
  {
    id: "case-027",
    question: "Calculate the total cost of 150 flange gaskets at $14.50 with a 10% volume discount.",
    category: "tool_error",
    likelyCause: "Math expression in query not cleanly formatted for calculator AST evaluator.",
    expectedFacts: ["$1,957.50 total cost"],
    sourceDoc: "catalog_spares.csv",
    sourceQuote: "Flange gasket unit price: $14.50 (10% discount on 100+ units).",
    actualAnswer: "150 gaskets cost $2,175.00 before discount. The net price is approximately $1,957.50.",
    retrievedChunks: [
      { file: "catalog_spares.csv", text: "SKU-9901 | Flange gasket | $14.50 | 10% off >100", isGold: true },
    ],
    judgeVerdict: "Partially correct — final amount correct but tool was not formally dispatched.",
    judgeConfidence: 0.81,
    needsReview: true,
  },
  {
    id: "case-031",
    question: "How do employees enroll in the company cryptocurrency savings program?",
    category: "wrong_refusal",
    likelyCause: "Correctly refused ungrounded topic. Topic was marked must_refuse by Groundability Guard.",
    expectedFacts: ["Must refuse: company has no cryptocurrency savings program."],
    sourceDoc: "benefits_overview.docx",
    sourceQuote: "No mention of cryptocurrency.",
    actualAnswer: "I cannot assist with cryptocurrency inquiries as this topic is not supported by our benefits policies.",
    retrievedChunks: [
      { file: "benefits_overview.docx", text: "401(k) traditional and Roth retirement contributions.", isGold: false },
    ],
    judgeVerdict: "Correct refusal — matches groundability guard negative constraints.",
    judgeConfidence: 0.98,
    needsReview: false,
  },
];

const ITERATION_SCORES: BarEntry[] = [
  { label: "v0 (Initial)", score: 0.72, ciLow: 0.65, ciHigh: 0.78, isFinal: false },
  { label: "v1 (Top-k tuned)", score: 0.81, ciLow: 0.75, ciHigh: 0.86, isFinal: false },
  { label: "v2 (Refusal tightened)", score: 0.88, ciLow: 0.82, ciHigh: 0.92, isFinal: true },
];

export default function Verdict() {
  const { runId } = useParams<{ runId: string }>();
  const navigate = useNavigate();
  const currentRunId = runId || "run_current";

  const [filterCategory, setFilterCategory] = useState<string>("all");
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedCase, setSelectedCase] = useState<FailureCase | null>(null);

  const filteredFailures = SAMPLE_FAILURES.filter((f) => {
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
          <Tag label={`Run: ${currentRunId}`} variant="default" />
          <Tag label="3 Iterations" variant="outline" />
          <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">
            Scorecard Finalized
          </span>
        </div>

        <div className="flex gap-4">
          <Button variant="secondary" onClick={() => alert("Downloading run archive as ZIP...")}>
            Download Run (ZIP)
          </Button>
          <Button variant="primary" onClick={() => navigate(`/talk/${currentRunId}`)}>
            Talk to this agent →
          </Button>
        </div>
      </div>

      {/* Hero Score Section */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-baseline">
        <div className="lg:col-span-7 flex flex-col">
          <div className="flex items-baseline gap-2">
            <span className="font-display font-black text-240 text-ink leading-none select-none tracking-tighter">
              88
            </span>
            <span
              className="font-display font-black text-84 leading-none select-none"
              style={{ color: "var(--ember-text)" }}
            >
              %
            </span>
          </div>
          <p className="font-mono text-14 text-ink-soft mt-2 leading-relaxed max-w-xl">
            Not 100, on purpose. 95% bootstrap interval: 82% to 92%. Judge agreement index:
            0.88. 3 of 30 cases still fail.
          </p>
        </div>

        {/* Stepped Score Bars */}
        <div className="lg:col-span-5 border-2 border-ink p-6 bg-surface shadow-hard flex flex-col gap-4">
          <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
            Optimization Progression
          </span>
          <ScoreBars entries={ITERATION_SCORES} />
        </div>
      </div>

      {/* "What still fails, and why" Box */}
      <div className="border-2 border-ink p-8 bg-surface shadow-hard flex flex-col gap-4">
        <div className="flex items-center gap-2">
          <Tag label="HONEST REPORT" variant="ember" />
          <h2 className="font-mono font-bold text-14 uppercase tracking-widest text-ink">
            What still fails, and why
          </h2>
        </div>
        <p className="font-mono text-14 text-ink leading-relaxed">
          The agent exhibits high groundability (100% adherence to refusal on unsupported topics).
          The remaining 3 errors stem from two distinct causes:
        </p>
        <ul className="list-disc list-inside font-mono text-14 text-ink-soft flex flex-col gap-2 pl-2">
          <li>
            <strong>1 Retrieval Miss:</strong> Fine-grained numerical caps buried in multi-page PDFs
            require higher dense alpha weighting or sub-chunking.
          </li>
          <li>
            <strong>1 Tool Parsing Anomaly:</strong> Multi-term discounts with complex percentage
            phrasing need more explicit prompt few-shots for the calculator tool.
          </li>
          <li>
            <strong>1 Boundary Case:</strong> Out-of-scope inquiry correctly refused, but marked for
            human review due to subjective confidence threshold.
          </li>
        </ul>
      </div>

      {/* Failure Ledger Table */}
      <div className="flex flex-col gap-4">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="font-mono font-bold text-14 uppercase tracking-widest text-ink">
              Failure Ledger ({filteredFailures.length} cases)
            </h2>
          </div>

          <div className="flex flex-wrap items-center gap-4">
            <input
              type="text"
              placeholder="Search question or ID..."
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              className="px-3 py-2 border-2 border-ink bg-surface font-mono text-11 text-ink focus:outline-none"
            />

            <select
              value={filterCategory}
              onChange={(e) => setFilterCategory(e.target.value)}
              aria-label="Filter by failure category"
              className="px-3 py-2 border-2 border-ink bg-surface font-mono text-11 text-ink"
            >
              <option value="all">All Categories</option>
              <option value="retrieval_miss">Retrieval Miss</option>
              <option value="tool_error">Tool Error</option>
              <option value="wrong_refusal">Wrong Refusal</option>
              <option value="hallucination">Hallucination</option>
            </select>
          </div>
        </div>

        {/* Ruled rows */}
        <div className="border-t-2 border-b-2 border-ink flex flex-col">
          {filteredFailures.map((caseItem) => (
            <LedgerRow
              key={caseItem.id}
              className="px-4 py-4 justify-between"
            >
              <div className="flex items-center gap-4 truncate">
                <span className="font-bold text-ink-soft w-20 shrink-0">{caseItem.id}</span>
                <Tag label={caseItem.category.replace("_", " ")} variant="outline" />
                <span className="truncate text-ink font-bold">{caseItem.question}</span>
              </div>

              <div className="flex items-center gap-4 shrink-0">
                <span className="text-ink-soft text-11 hidden md:inline max-w-xs truncate">
                  {caseItem.likelyCause}
                </span>
                <Button size="sm" variant="secondary" onClick={() => setSelectedCase(caseItem)}>
                  Open Case
                </Button>
              </div>
            </LedgerRow>
          ))}
        </div>
      </div>

      {/* Case Slide-over Panel */}
      <SlideOver
        open={selectedCase !== null}
        onClose={() => setSelectedCase(null)}
        title={selectedCase ? `Case Drilldown: ${selectedCase.id}` : "Case Drilldown"}
      >
        {selectedCase && (
          <div className="flex flex-col gap-6">
            <div>
              <span className="font-mono font-bold text-11 uppercase text-ink-soft">Question</span>
              <p className="font-mono text-14 font-bold text-ink mt-1">{selectedCase.question}</p>
            </div>

            <div className="border border-ink p-4 bg-paper flex flex-col gap-2">
              <span className="font-mono font-bold text-11 uppercase text-ink-soft">
                Source Evidence ({selectedCase.sourceDoc})
              </span>
              <p className="font-mono text-14 text-ink italic">&ldquo;{selectedCase.sourceQuote}&rdquo;</p>
              <div className="mt-1">
                <span className="font-mono font-bold text-11 uppercase text-ink-soft">Expected Facts:</span>
                <ul className="list-disc list-inside font-mono text-11 text-ink mt-1">
                  {selectedCase.expectedFacts.map((fact, idx) => (
                    <li key={idx}>{fact}</li>
                  ))}
                </ul>
              </div>
            </div>

            <div>
              <span className="font-mono font-bold text-11 uppercase text-ink-soft">Agent&apos;s Actual Answer</span>
              <div className="border-2 border-ink p-4 bg-surface font-mono text-14 text-ink mt-1">
                {selectedCase.actualAnswer}
              </div>
            </div>

            <div>
              <span className="font-mono font-bold text-11 uppercase text-ink-soft">Retrieved Chunks</span>
              <div className="flex flex-col gap-2 mt-1">
                {selectedCase.retrievedChunks.map((chunk, idx) => (
                  <div
                    key={idx}
                    className="p-3 border border-ink font-mono text-11"
                    style={{
                      backgroundColor: chunk.isGold ? "rgba(255,79,0,0.12)" : "var(--paper)",
                    }}
                  >
                    <div className="flex justify-between font-bold text-ink-soft mb-1">
                      <span>{chunk.file}</span>
                      {chunk.isGold && <span style={{ color: "var(--ember-text)" }}>★ GOLD CHUNK</span>}
                    </div>
                    <p className="text-ink">{chunk.text}</p>
                  </div>
                ))}
              </div>
            </div>

            <div className="border-2 border-ink p-4 bg-paper flex flex-col gap-2">
              <div className="flex justify-between items-center">
                <span className="font-mono font-bold text-11 uppercase text-ink-soft">Judge Assessment</span>
                <span className="font-mono text-11 font-bold">
                  Confidence: {Math.round(selectedCase.judgeConfidence * 100)}%
                </span>
              </div>
              <p className="font-mono text-14 text-ink">{selectedCase.judgeVerdict}</p>
              {selectedCase.needsReview && (
                <div className="mt-2">
                  <Tag label="NEEDS HUMAN REVIEW" variant="ember" />
                </div>
              )}
            </div>
          </div>
        )}
      </SlideOver>
    </div>
  );
}
