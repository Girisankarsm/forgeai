import { useEffect, useState } from "react";
import { useParams, Link } from "react-router-dom";
import Tag from "@/ui/Tag";
import LedgerRow from "@/ui/LedgerRow";
import DiffView from "@/ui/DiffView";
import SourceBadge from "@/ui/SourceBadge";
import Button from "@/ui/Button";
import { API_BASE } from "@/api/client";
import {
  fetchJson,
  isJsonObject,
  jsonArray,
  jsonBoolean,
  jsonNumber,
  jsonString,
} from "@/api/json";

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
  hasPatch: boolean;
  kept: boolean;
  rollbackReason?: string;
  diffLines: DiffLine[];
}

export default function Diffs() {
  const { runId } = useParams<{ runId: string }>();
  const [loading, setLoading] = useState(true);
  const [diffs, setDiffs] = useState<OptimizerDiffEntry[]>([]);
  const [activeDiffId, setActiveDiffId] = useState<string>("");
  const [runInfo, setRunInfo] = useState<{
    status?: string;
    failed_stage?: string;
    failed_reason_code?: string;
    failed_reason?: string;
  } | null>(null);
  const [retrying, setRetrying] = useState(false);
  const [retryError, setRetryError] = useState<string | null>(null);

  useEffect(() => {
    let active = true;
    if (!runId) {
      setLoading(false);
      return;
    }

    setLoading(true);
    fetchJson(`${API_BASE}/runs/${runId}`)
      .then((data) => {
        if (!active || !isJsonObject(data)) return;
        setRunInfo({
          status: jsonString(data.status),
          failed_stage: jsonString(data.failed_stage),
          failed_reason_code: jsonString(data.failed_reason_code),
          failed_reason: jsonString(data.failed_reason),
        });
      })
      .catch(() => {});

    fetchJson(`${API_BASE}/runs/${runId}/changelog`)
      .then((data) => {
        if (!active) return;
        const formatted: OptimizerDiffEntry[] = jsonArray(data).flatMap((raw, idx) => {
          if (!isJsonObject(raw)) return [];
          const patches = jsonArray(raw.patches);
          const patch = patches.find(isJsonObject) ?? {};
          const hasPatch = Object.keys(patch).length > 0;
          const failuresTargeted = jsonArray(raw.failure_ids_addressed).filter(
            (failureId): failureId is string => typeof failureId === "string",
          );
          const iteration = jsonNumber(raw.iteration, idx + 1);
          const path = jsonString(patch.path, hasPatch ? "definition" : "");
          const before = typeof patch.before === "string" ? patch.before : null;
          const after = typeof patch.after === "string" ? patch.after : null;
          const diffLines: DiffLine[] = !hasPatch
            ? [{ type: "unchanged", content: "No patch available for this iteration." }]
            : before !== null && after !== null
              ? [
                  ...before.split("\n").map((content) => ({ type: "removed" as const, content })),
                  ...after.split("\n").map((content) => ({ type: "added" as const, content })),
                ]
              : [
                  {
                    type: "added",
                    content: `${path}: ${JSON.stringify(patch.value)}`,
                  },
                ];
          return {
            id: `diff-${idx + 1}`,
            iteration,
            operation: jsonString(patch.op, hasPatch ? "patch" : "no patch"),
            path,
            reason: jsonString(
              patch.rationale,
              hasPatch ? "Automated optimizer patch" : "No patch was available for this iteration.",
            ),
            failuresTargeted,
            scoreBefore: jsonNumber(raw.score_before),
            scoreAfter: jsonNumber(raw.score_after),
            hasPatch,
            kept: jsonBoolean(raw.kept, false),
            rollbackReason: jsonString(raw.rollback_reason) || undefined,
            diffLines: [
              { type: "unchanged", content: `// Iteration ${iteration}` },
              ...diffLines,
            ],
          };
        });
        setDiffs(formatted);
        if (formatted.length > 0) {
          setActiveDiffId(formatted[0].id);
        }
      })
      .catch((error: unknown) => {
        console.warn("Could not load optimizer changelog:", error);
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
            {runInfo.failed_reason || "The run failed before optimizer iterations could run."}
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
            {runInfo.failed_reason || "The run failed before optimizer completion."}
          </p>
        </section>
      )}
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
                  <Tag
                    label={
                      !diff.hasPatch ? "NO PATCH" : diff.kept ? "KEPT" : "ROLLED BACK"
                    }
                    variant={diff.kept ? "default" : "outline"}
                  />
                </div>
                <span
                  className={`text-12 font-mono ${
                    diff.id === activeDiff.id ? "text-paper" : "text-ink-soft"
                  }`}
                >
                  {diff.operation}
                </span>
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
