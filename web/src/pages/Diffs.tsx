import { useState } from "react";
import { useParams } from "react-router-dom";
import DiffView, { DiffLine } from "../ui/DiffView";
import LedgerRow from "../ui/LedgerRow";
import Tag from "../ui/Tag";

interface OptimizerDiffEntry {
  id: string;
  iteration: number;
  operation: string;
  path: string;
  reason: string;
  failuresTargeted: string[];
  scoreBefore: number;
  scoreAfter: number;
  kept: boolean;
  rollbackReason?: string;
  diffLines: DiffLine[];
}

const SAMPLE_DIFFS: OptimizerDiffEntry[] = [
  {
    id: "diff-001",
    iteration: 1,
    operation: "set_top_k",
    path: "retrieval.top_k",
    reason: "Address retrieval miss on fine-grained travel breakfast cap.",
    failuresTargeted: ["case-012", "case-018"],
    scoreBefore: 0.72,
    scoreAfter: 0.81,
    kept: true,
    diffLines: [
      { type: "unchanged", content: '  "retrieval": {' },
      { type: "removed", content: '    "top_k": 3,' },
      { type: "added", content: '    "top_k": 5,' },
      { type: "unchanged", content: '    "hybrid_alpha": 0.5' },
      { type: "unchanged", content: "  }" },
    ],
  },
  {
    id: "diff-002",
    iteration: 2,
    operation: "tighten_refusal_prompt",
    path: "system_prompt",
    reason: "Refuse cryptocurrency and non-supported financial instruments with explicit refusal rules.",
    failuresTargeted: ["case-031"],
    scoreBefore: 0.81,
    scoreAfter: 0.88,
    kept: true,
    diffLines: [
      { type: "unchanged", content: "You are an HR benefits assistant." },
      { type: "added", content: "Explicitly refuse questions on crypto investments or unauthorized securities." },
      { type: "unchanged", content: "Always ground statements in retrieved documentation." },
    ],
  },
  {
    id: "diff-003",
    iteration: 3,
    operation: "lower_min_score",
    path: "retrieval.min_score",
    reason: "Attempted to capture weak peripheral matches by lowering min_score threshold from 0.1 to 0.01.",
    failuresTargeted: ["case-027"],
    scoreBefore: 0.88,
    scoreAfter: 0.82,
    kept: false,
    rollbackReason: "Regressed overall score from 88% down to 82% due to noisy retrieval chunks. ROLLED BACK.",
    diffLines: [
      { type: "unchanged", content: '  "retrieval": {' },
      { type: "removed", content: '    "min_score": 0.10' },
      { type: "added", content: '    "min_score": 0.01' },
      { type: "unchanged", content: "  }" },
    ],
  },
];

export default function Diffs() {
  const { runId } = useParams<{ runId: string }>();
  const currentRunId = runId || "run_current";
  const [selectedDiffId, setSelectedDiffId] = useState<string>("diff-001");

  const activeDiff = SAMPLE_DIFFS.find((d) => d.id === selectedDiffId) || SAMPLE_DIFFS[0];

  return (
    <div className="flex flex-col gap-8 py-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-ink pb-6">
        <div className="flex items-center gap-3">
          <Tag label={`Run: ${currentRunId}`} variant="default" />
          <Tag label="Optimizer Changelog" variant="outline" />
          <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">
            {SAMPLE_DIFFS.length} Patches Evaluated
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Ledger of Changes */}
        <div className="lg:col-span-5 flex flex-col gap-4">
          <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
            Change Log History
          </span>

          <div className="border-t-2 border-b-2 border-ink flex flex-col">
            {SAMPLE_DIFFS.map((entry) => {
              const isSelected = entry.id === selectedDiffId;
              const isRolledBack = !entry.kept;
              return (
                <LedgerRow
                  key={entry.id}
                  selected={isSelected}
                  onClick={() => setSelectedDiffId(entry.id)}
                  className="px-4 py-4 flex-col items-start gap-2"
                >
                  <div className="flex items-center justify-between w-full">
                    <div className="flex items-center gap-2">
                      <span className="font-bold text-11">Iter {entry.iteration}</span>
                      <Tag
                        label={entry.kept ? "KEPT" : "ROLLED BACK"}
                        variant={entry.kept ? "ember" : "outline"}
                      />
                    </div>
                    <span className="text-11 font-bold">
                      {Math.round(entry.scoreBefore * 100)}% → {Math.round(entry.scoreAfter * 100)}%
                    </span>
                  </div>

                  <p
                    className={[
                      "font-mono text-14 mt-1",
                      isRolledBack ? "line-through opacity-60 text-ink-soft" : "text-ink font-bold",
                    ].join(" ")}
                  >
                    {entry.operation} ({entry.path})
                  </p>

                  <span className="font-mono text-11 text-ink-soft truncate w-full">
                    Targets: {entry.failuresTargeted.join(", ")}
                  </span>
                </LedgerRow>
              );
            })}
          </div>
        </div>

        {/* Right Column: Diff Viewer & Metadata */}
        <div className="lg:col-span-7 flex flex-col gap-6">
          <div className="border-2 border-ink p-6 bg-surface shadow-hard flex flex-col gap-4">
            <div className="flex items-center justify-between">
              <h2 className="font-mono font-bold text-14 uppercase tracking-widest text-ink">
                Patch Details: {activeDiff.operation}
              </h2>
              <Tag
                label={activeDiff.kept ? "APPLIED" : "ROLLED BACK"}
                variant={activeDiff.kept ? "ember" : "default"}
              />
            </div>

            <div className="flex flex-col gap-1 border-t border-ink pt-3 font-mono text-14">
              <span className="font-bold text-ink">Reason / Hypothesis:</span>
              <p className="text-ink-soft">{activeDiff.reason}</p>
            </div>

            {!activeDiff.kept && activeDiff.rollbackReason && (
              <div
                role="alert"
                className="border border-ink p-3 bg-paper font-mono text-11 text-ember-text font-bold"
              >
                ⚠ {activeDiff.rollbackReason}
              </div>
            )}

            <div className="flex flex-col gap-2 border-t border-ink pt-3">
              <span className="font-mono font-bold text-11 uppercase text-ink-soft">
                Agent Definition Diff ({activeDiff.path})
              </span>
              <DiffView lines={activeDiff.diffLines} />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
