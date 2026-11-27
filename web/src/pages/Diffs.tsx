import React, { useEffect, useState } from "react";
import { useParams, Link } from "react-router-dom";
import Tag from "@/ui/Tag";
import LedgerRow from "@/ui/LedgerRow";
import DiffView from "@/ui/DiffView";
import SourceBadge from "@/ui/SourceBadge";
import Button from "@/ui/Button";

interface DiffLine {
  type: "added" | "removed" | "unchanged";
  content: string;
}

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

export default function Diffs() {
  const { runId } = useParams<{ runId: string }>();
  const [loading, setLoading] = useState(true);
  const [diffs, setDiffs] = useState<OptimizerDiffEntry[]>([]);
  const [activeDiffId, setActiveDiffId] = useState<string>("");

  useEffect(() => {
    let active = true;
    if (!runId) {
      setLoading(false);
      return;
    }

    setLoading(true);
    fetch(`http://localhost:8000/api/runs/${runId}/changelog`)
      .then((res) => {
        if (!res.ok) throw new Error("Changelog not found");
        return res.json();
      })
      .then((data: any[]) => {
        if (!active) return;
        const formatted: OptimizerDiffEntry[] = data.map((entry, idx) => {
          const patch = entry.patches?.[0] || {};
          return {
            id: `diff-${idx + 1}`,
            iteration: entry.iteration || idx + 1,
            operation: patch.op || "patch",
            path: patch.path || "definition",
            reason: patch.rationale || "Automated optimizer patch",
            failuresTargeted: entry.failure_ids_addressed || [],
            scoreBefore: entry.score_before || 0.0,
            scoreAfter: entry.score_after || 0.0,
            kept: entry.kept !== false,
            rollbackReason: entry.rollback_reason,
            diffLines: [
              { type: "unchanged", content: `// Iteration ${entry.iteration}` },
              { type: "added", content: `+ ${patch.path}: ${JSON.stringify(patch.value)}` },
            ],
          };
        });
        setDiffs(formatted);
        if (formatted.length > 0) {
          setActiveDiffId(formatted[0].id);
        }
      })
      .catch(() => {
        if (active) setDiffs([]);
      })
      .finally(() => {
        if (active) setLoading(false);
      });

    return () => {
      active = false;
    };
  }, [runId]);

  if (!runId) {
    return (
      <div className="flex flex-col items-center justify-center py-20 gap-4 text-center">
        <SourceBadge source="empty" />
        <h2 className="font-display font-bold text-24 uppercase text-ink">No Run Selected</h2>
        <p className="text-14 font-mono text-ink-soft max-w-md">
          Select a run from the Archive to inspect optimizer diffs.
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
        <p className="font-mono text-14 text-ink-soft animate-pulse">Loading optimizer change log...</p>
      </div>
    );
  }

  if (diffs.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center py-20 gap-4 text-center">
        <SourceBadge source="empty" runId={runId} />
        <h2 className="font-display font-bold text-24 uppercase text-ink">Zero Optimizer Diffs</h2>
        <p className="text-14 font-mono text-ink-soft max-w-md">
          Run <span className="font-bold">{runId}</span> had no optimizer iterations or was completed on v0.
        </p>
        <Link to={`/verdict/${runId}`}>
          <Button variant="secondary">View Verdict</Button>
        </Link>
      </div>
    );
  }

  const activeDiff = diffs.find((d) => d.id === activeDiffId) || diffs[0];

  return (
    <div className="flex flex-col gap-12 py-4">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-ink pb-6">
        <div className="flex items-center gap-3">
          <SourceBadge source="live" runId={runId} />
          <Tag label={`${diffs.length} Change(s)`} variant="outline" />
          <span className="font-mono text-12 uppercase tracking-wider text-ink-soft">
            Optimizer Change Log
          </span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        <div className="lg:col-span-5 flex flex-col border-2 border-ink bg-surface shadow-hard">
          <div className="p-4 border-b-2 border-ink bg-paper">
            <h2 className="font-mono font-bold text-12 uppercase tracking-wider text-ink">
              Iterations & Patches
            </h2>
          </div>
          <div className="flex flex-col">
            {diffs.map((diff) => (
              <LedgerRow
                key={diff.id}
                onClick={() => setActiveDiffId(diff.id)}
                selected={diff.id === activeDiff.id}
                className="px-4 py-4 flex-col items-start gap-2"
              >
                <div className="flex items-center justify-between w-full">
                  <span className="font-bold">Iteration {diff.iteration}</span>
                  <Tag label={diff.kept ? "KEPT" : "ROLLED BACK"} variant={diff.kept ? "default" : "outline"} />
                </div>
                <span className="text-12 font-mono text-ink-soft">{diff.operation}</span>
              </LedgerRow>
            ))}
          </div>
        </div>

        <div className="lg:col-span-7 flex flex-col gap-4 border-2 border-ink p-6 bg-surface shadow-hard">
          <h3 className="font-display font-bold text-18 uppercase text-ink">
            Patch Details: {activeDiff.operation}
          </h3>
          <p className="font-mono text-13 text-ink-soft">{activeDiff.reason}</p>
          <DiffView lines={activeDiff.diffLines} />
        </div>
      </div>
    </div>
  );
}
