import { useState, useEffect } from "react";
import { Link, useParams, useNavigate } from "react-router-dom";
import { useSSE } from "../hooks/useSSE";
import { API_BASE } from "../api/client";
import Button from "../ui/Button";
import HeatRail from "../ui/HeatRail";
import LogPane from "../ui/LogPane";
import Meter from "../ui/Meter";
import Tag from "../ui/Tag";
import {
  fetchJson,
  isJsonObject,
  jsonArray,
  jsonNumber,
  jsonString,
} from "../api/json";

interface RequirementsSummary {
  scope?: string;
  must_answer_topics?: string[];
  assumptions?: string[];
}

interface StageTelemetry {
  durationMs: number;
  durationKnown: boolean;
  tokensUsed: number;
}

interface TraceTelemetry {
  tokensUsed: number;
  latencyMs: number;
  elapsedMs: number | null;
  stages: Record<string, StageTelemetry>;
}

function summarizeTrace(value: unknown): TraceTelemetry {
  const events = jsonArray(value).filter(isJsonObject);
  const starts = new Map<string, { stage: string; timestamp: number }>();
  const stageDurations = new Map<string, number>();
  const stages: Record<string, StageTelemetry> = {};
  let tokensUsed = 0;
  let latencyMs = 0;
  let firstTimestamp = Number.POSITIVE_INFINITY;
  let lastTimestamp = 0;

  for (const event of events) {
    const data = isJsonObject(event.data) ? event.data : {};
    const timestamp = [
      event.timestamp,
      event.ts,
      data.timestamp,
      data.ts,
      event.started_at,
      data.started_at,
    ].find(
      (value): value is number =>
        typeof value === "number" && Number.isFinite(value) && value > 0,
    ) ?? 0;
    if (timestamp > 0) {
      firstTimestamp = Math.min(firstTimestamp, timestamp);
      lastTimestamp = Math.max(lastTimestamp, timestamp);
    }

    const eventName = jsonString(event.event);
    const rawStage = jsonString(event.stage, jsonString(data.stage));
    const stage = rawStage === "optimizer_agent" ? "optimizer" : rawStage;
    const iteration = jsonNumber(event.iteration, jsonNumber(data.iteration, -1));
    const executionKey = `${stage}:${iteration >= 0 ? iteration : "single"}`;
    if (eventName === "stage_started" && stage && timestamp > 0) {
      starts.set(executionKey, { stage, timestamp });
    }
    if (eventName === "stage_done" && stage && timestamp > 0) {
      const start = starts.get(executionKey);
      if (start) {
        stageDurations.set(
          stage,
          (stageDurations.get(stage) ?? 0) + (timestamp - start.timestamp) * 1000,
        );
        starts.delete(executionKey);
      }
    }

    const promptTokens = jsonNumber(event.prompt_tokens, jsonNumber(data.prompt_tokens));
    const completionTokens = jsonNumber(
      event.completion_tokens,
      jsonNumber(data.completion_tokens),
    );
    const callTokens = promptTokens + completionTokens;
    const callLatency = jsonNumber(event.latency_ms, jsonNumber(data.latency_ms));
    if (eventName !== "stage_done") {
      tokensUsed += callTokens;
      latencyMs += callLatency;
      if (stage && (callTokens > 0 || callLatency > 0)) {
        const current = stages[stage] ?? {
          durationMs: 0,
          durationKnown: false,
          tokensUsed: 0,
        };
        stages[stage] = { ...current, tokensUsed: current.tokensUsed + callTokens };
      }
    }
  }

  for (const [stage, durationMs] of stageDurations) {
    const current = stages[stage] ?? {
      durationMs: 0,
      durationKnown: false,
      tokensUsed: 0,
    };
    stages[stage] = { ...current, durationMs, durationKnown: true };
  }
  for (const { stage, timestamp } of starts.values()) {
    const current = stages[stage] ?? {
      durationMs: 0,
      durationKnown: false,
      tokensUsed: 0,
    };
    stages[stage] = {
      ...current,
      durationMs: current.durationMs + Math.max(0, Date.now() - timestamp * 1000),
      durationKnown: true,
    };
  }

  return {
    tokensUsed,
    latencyMs,
    elapsedMs:
      Number.isFinite(firstTimestamp) && lastTimestamp > firstTimestamp
        ? (lastTimestamp - firstTimestamp) * 1000
        : null,
    stages,
  };
}

export default function Build() {
  const { runId } = useParams<{ runId: string }>();
  const navigate = useNavigate();
  const currentRunId = runId ?? "";

  const {
    stages,
    logs,
    meter,
    alert,
    checkpoint,
    completed,
    failed,
    connected,
    runStatus,
    budgetExhausted,
    failedStage,
    failedReasonCode,
    failedReason,
    agentName,
    reviewRequirements,
    autoMode,
    intakeSource,
    intakeQuestionCount,
    intakeQuestions,
    intakeAnswers,
  } = useSSE(runId || null);
  const cancelled = runStatus === "cancelled";
  const interrupted = runStatus === "interrupted";

  const [selectedStage, setSelectedStage] = useState<string | null>(null);
  const [showCancelConfirm, setShowCancelConfirm] = useState(false);
  const [showCheckpoint, setShowCheckpoint] = useState(false);
  const [reqApproved, setReqApproved] = useState(false);
  const [approving, setApproving] = useState(false);
  const [checkpointReqs, setCheckpointReqs] = useState<RequirementsSummary | null>(null);
  const [requirementsSummary, setRequirementsSummary] = useState<RequirementsSummary | null>(null);
  const [requirementsError, setRequirementsError] = useState<string | null>(null);
  const [traceTotals, setTraceTotals] = useState<TraceTelemetry | null>(null);
  const [actionError, setActionError] = useState<string | null>(null);
  const [retrying, setRetrying] = useState(false);

  // Sync checkpoint data from SSE or API
  useEffect(() => {
    if (checkpoint?.requirements) {
      setCheckpointReqs(checkpoint.requirements);
      setShowCheckpoint(true);
    }
  }, [checkpoint]);

  // Initial fetch on mount to hydrate state if page was refreshed
  useEffect(() => {
    if (!runId) return;
    fetchJson(`${API_BASE}/runs/${runId}`)
      .then((data) => {
        if (isJsonObject(data)) {
          setReqApproved(data.approved === true);
          if (data.status === "paused") {
            setShowCheckpoint(true);
          }
        }
      })
      .catch((err: unknown) => console.warn("Could not fetch run status:", err));
  }, [runId]);

  // Poll persisted telemetry so live and completed builds use the same source of truth.
  useEffect(() => {
    if (!runId) return;
    let active = true;
    const loadTrace = () => {
      void fetchJson(`${API_BASE}/runs/${runId}/trace`)
        .then((events) => {
          if (active) setTraceTotals(summarizeTrace(events));
        })
        .catch((error: unknown) => {
          if (active) console.warn("Could not load build telemetry:", error);
        });
    };
    loadTrace();
    const timer = completed ? undefined : window.setInterval(loadTrace, 2000);
    return () => {
      active = false;
      if (timer !== undefined) window.clearInterval(timer);
    };
  }, [runId, completed]);

  // Derive current stage with complete null-safety
  const safeStages = Array.isArray(stages) && stages.length > 0 ? stages : [];
  const intakeCompleted = safeStages.some(
    (stage) => stage.id === "intake" && (stage.status === "done" || stage.status === "degraded"),
  );
  const activeStage =
    safeStages.find((stage) => stage.status === "current") ||
    safeStages.find((stage) => stage.status === "pending") ||
    safeStages.find((stage) => stage.status === "failed") ||
    safeStages[safeStages.length - 1] || {
      id: "intake",
      label: "Intake",
      status: "pending",
    };
  const activeStageIdx = Math.max(1, safeStages.findIndex((s) => s.id === activeStage.id) + 1);
  const hasStageActivity = safeStages.some((stage) => stage.status !== "pending");
  const hasTraceActivity =
    traceTotals !== null &&
    (traceTotals.tokensUsed > 0 ||
      traceTotals.latencyMs > 0 ||
      traceTotals.elapsedMs !== null ||
      Object.values(traceTotals.stages).some(
        (stage) => stage.durationKnown || stage.tokensUsed > 0,
      ));
  const staleWithoutActivity =
    (runStatus === "queued" || runStatus === "interrupted") &&
    !hasStageActivity &&
    !hasTraceActivity;
  const intakeNote =
    autoMode
      ? "Auto mode: no questions asked."
      : intakeSource === "auto_default"
      ? intakeQuestionCount === 0
        ? "No clarifying questions needed."
        : intakeQuestionCount !== null
          ? `Defaults applied to ${intakeQuestionCount} clarifying question${intakeQuestionCount === 1 ? "" : "s"}.`
          : "Default answers were applied."
      : intakeSource === "user"
        ? intakeQuestionCount === 0
          ? "No clarifying questions needed."
          : intakeQuestionCount !== null
            ? `Interactive intake: ${intakeQuestionCount} clarifying question${intakeQuestionCount === 1 ? "" : "s"} answered by the user.`
            : "Interactive intake completed."
        : intakeCompleted
          ? "Intake mode details are unavailable."
          : "Intake mode details will appear after intake completes.";

  useEffect(() => {
    if (!runId || !intakeCompleted) return;
    let active = true;
    fetchJson(`${API_BASE}/runs/${runId}/requirements`)
      .then((data) => {
        if (!isJsonObject(data)) {
          throw new Error("Requirements response was not a JSON object.");
        }
        if (!active) return;
        setRequirementsSummary({
          scope: jsonString(data.scope) || undefined,
          must_answer_topics: jsonArray(data.must_answer_topics).filter(
            (topic): topic is string => typeof topic === "string",
          ),
          assumptions: jsonArray(data.assumptions).filter(
            (assumption): assumption is string => typeof assumption === "string",
          ),
        });
      })
      .catch((error: unknown) => {
        if (!active) return;
        const message =
          error instanceof Error ? error.message : "Requirements could not be loaded.";
        setRequirementsError(message);
        console.warn("Could not load intake assumptions:", error);
      });
    return () => {
      active = false;
    };
  }, [runId, intakeCompleted]);

  const handleCancel = async () => {
    try {
      const response = await fetch(`${API_BASE}/runs/${currentRunId}/cancel`, {
        method: "POST",
      });
      if (!response.ok) throw new Error("The build could not be cancelled.");
      navigate("/brief");
    } catch (error) {
      setActionError(
        error instanceof Error ? error.message : "The build could not be cancelled. Retry.",
      );
    }
  };

  const handleApproveCheckpoint = async () => {
    if (!checkpoint?.paused && !showCheckpoint) return;
    setApproving(true);
    setActionError(null);
    try {
      if (runId) {
        const response = await fetch(`${API_BASE}/runs/${runId}/approve`, {
          method: "POST",
        });
        if (!response.ok) throw new Error("The checkpoint is not waiting for approval.");
        setReqApproved(true);
        setShowCheckpoint(false);
      }
    } catch (err) {
      setActionError(
        err instanceof Error ? err.message : "Could not approve the checkpoint. Retry.",
      );
    } finally {
      setApproving(false);
    }
  };

  if (!runId) {
    return (
      <div className="flex flex-col items-center justify-center gap-4 py-20 text-center">
        <Tag label="NO ACTIVE RUN" variant="outline" />
        <h1 className="font-display font-bold text-24 uppercase text-ink">Build Queue Empty</h1>
        <p className="max-w-md font-mono text-14 text-ink-soft">
          Start a build or select an existing run from the Archive to inspect its progress.
        </p>
        <div className="flex gap-3">
          <Link to="/brief"><Button variant="primary">Start a Build</Button></Link>
          <Link to="/archive"><Button variant="secondary">Open Archive</Button></Link>
        </div>
      </div>
    );
  }

  if (staleWithoutActivity) {
    const queued = runStatus === "queued";
    return (
      <div className="flex flex-col items-center justify-center gap-4 py-20 text-center">
        <Tag label={queued ? "NOT STARTED" : "INTERRUPTED"} variant="outline" />
        <h1 className="font-display font-bold text-24 uppercase text-ink">
          {queued ? "Not started" : "Interrupted"}
        </h1>
        <p className="max-w-md font-mono text-14 text-ink-soft">
          No build activity was recorded for this run.
        </p>
        <div className="flex gap-3">
          <Link to="/brief"><Button variant="primary">Open Brief</Button></Link>
          <Link to="/archive"><Button variant="secondary">Open Archive</Button></Link>
        </div>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-8 py-4">
      {/* Top Status & Title Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-ink pb-6">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-3">
            <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">
              Agent: {agentName || "pending"}
            </span>
            <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">
              {failed
                ? `STATUS: FAILED${failedStage ? ` (${failedStage.toUpperCase()})` : ""}`
                : cancelled
                  ? "STATUS: CANCELLED"
                  : interrupted
                    ? "STATUS: INTERRUPTED"
                : completed
                ? runStatus === "completed_with_warnings"
                  ? "STATUS: COMPLETED WITH WARNINGS"
                  : "STATUS: COMPLETED"
                : connected
                ? "STATUS: LIVE"
                : "STATUS: CONNECTING..."}
            </span>
          </div>
          <h1 className="font-display font-black text-64 text-ink leading-tight tracking-tight">
            {failed
              ? "Build Failed"
              : cancelled
                ? "Build Cancelled"
                : interrupted
                  ? "Build Interrupted"
                  : completed
                  ? runStatus === "completed_with_warnings"
                    ? "Build complete (with warnings)"
                    : "Build complete"
                    : `Stage 0${activeStageIdx}: ${activeStage.label}`}
          </h1>
          {failed && failedStage && (
            <div className="mt-2 p-3 border-2 border-red-600 bg-red-50 text-red-900 font-mono text-12 max-w-2xl">
              <span className="font-bold uppercase tracking-wider block mb-1">
                Failure in stage: {failedStage || "unknown"}
              </span>
              <span className="block font-bold">Reason code: {failedReasonCode || "stage_failed"}</span>
              <p className="whitespace-pre-wrap">{failedReason || "A pipeline stage failed to pass gates."}</p>
            </div>
          )}
        </div>

        <div className="flex items-center gap-4">
          {failed ? (
            <div className="flex items-center gap-3">
              <Button
                variant="primary"
                disabled={retrying}
                onClick={() => {
                  if (!runId || retrying) return;
                  setRetrying(true);
                  const url = `${API_BASE}/runs/${runId}/retry${failedStage ? `?from_stage=${encodeURIComponent(failedStage)}` : ""}`;
                  fetch(url, { method: "POST" })
                    .then((r) => {
                      if (!r.ok) throw new Error("Retry request failed");
                      window.location.reload();
                    })
                    .catch((err: unknown) => {
                      setActionError(err instanceof Error ? err.message : "Retry failed");
                      setRetrying(false);
                    });
                }}
                className="py-3 px-6"
              >
                {retrying ? "Retrying..." : `Retry from ${failedStage || "failed stage"}`}
              </Button>
              <Button
                variant="secondary"
                onClick={() => navigate("/brief")}
                className="py-3 px-6"
              >
                Start New Run
              </Button>
            </div>
          ) : completed ? (
            <Button
              variant="primary"
              onClick={() => navigate(`/verdict/${currentRunId}`)}
              className="py-3 px-6"
            >
              View Verdict →
            </Button>
          ) : cancelled || interrupted ? (
            <Button variant="secondary" onClick={() => navigate("/brief")} className="py-3 px-6">
              Start New Run
            </Button>
          ) : (
            <Button
              variant="secondary"
              onClick={() => setShowCancelConfirm(true)}
              className="py-3 px-4"
            >
              Cancel Build
            </Button>
          )}
        </div>
      </div>

      {/* Cancel Modal */}
      {showCancelConfirm && (
        <div role="dialog" aria-modal="true" aria-label="Confirm build cancellation" className="fixed inset-0 z-50 flex items-center justify-center p-4 bg-ink/60">
          <div className="border-2 border-ink p-6 bg-surface shadow-hard max-w-md w-full flex flex-col gap-4">
            <h2 className="font-mono font-bold text-14 uppercase tracking-widest text-ink">
              Abort this run?
            </h2>
            <p className="font-mono text-14 text-ink-soft">
              This will terminate model execution and discard unpersisted work.
            </p>
            <div className="flex justify-end gap-3 pt-2">
              <Button variant="secondary" size="sm" onClick={() => setShowCancelConfirm(false)}>
                Resume
              </Button>
              <Button
                variant="primary"
                size="sm"
                onClick={() => {
                  void handleCancel();
                }}
              >
                Confirm Abort
              </Button>
            </div>
          </div>
        </div>
      )}

      {/* Heat Rail */}
      <div className="flex flex-col gap-2">
        <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink-soft">
          Pipeline Progress
        </span>
        <HeatRail stages={safeStages} onStageClick={(id) => setSelectedStage(id)} />
      </div>

      {/* Stage Details Inspection Drawer / Box */}
      {selectedStage && (
        <div className="border-2 border-ink p-4 bg-surface flex justify-between items-center">
          <span className="font-mono text-11 uppercase tracking-widest">
            Selected Stage: <strong>{selectedStage}</strong> (Output artifacts cached to disk)
          </span>
          <button
            onClick={() => setSelectedStage(null)}
            className="font-mono text-11 font-bold px-2 py-1 border border-ink hover:bg-ink hover:text-paper"
            aria-label="Close stage details"
          >
            ✕
          </button>
        </div>
      )}

      {/* Main 2-Column Dashboard */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-8 items-start">
        {/* Left Column: Furnace Log */}
        <div className="lg:col-span-8 flex flex-col gap-4">
          <div className="flex justify-between items-center">
            <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
              Furnace Log (Live Stream)
            </span>
            <span className="font-mono text-11 text-ink-soft">Auto-scrolls on new event</span>
          </div>

          <LogPane lines={logs} maxHeight="420px" />

          {/* Groundability Findings Real-time Alert */}
          {alert && (
            <div
              role="alert"
              className="border-2 border-ink p-4 bg-paper shadow-hard flex flex-col gap-2"
              style={{ borderLeftColor: "var(--ember)", borderLeftWidth: "8px" }}
            >
              <div className="flex items-center gap-2">
                <Tag label={alert.level.toUpperCase()} variant="ember" />
                <span className="font-mono font-bold text-14 text-ink">{alert.title}</span>
              </div>
              <p className="font-mono text-14 text-ink-soft">{alert.message}</p>
            </div>
          )}
        </div>

        {/* Right Column: Meters, Intake Chat, & Requirements Checkpoint */}
        <div className="lg:col-span-4 flex flex-col gap-6">
          {/* Real-time Meters */}
          <div className="border-2 border-ink p-6 bg-surface flex flex-col gap-4 shadow-hard">
            <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
              Resource Meters
            </span>

            {meter.tokensBudget === null ? (
              <span className="font-mono text-11 text-ink-soft">Loading run token budget…</span>
            ) : (
              <Meter
                label="Tokens Used (Prompt + Completion)"
                value={traceTotals ? traceTotals.tokensUsed : meter.tokensUsed}
                max={meter.tokensBudget}
                warnThreshold={meter.tokensBudget * 0.85}
                budgetReached={budgetExhausted}
              />
            )}

            <div className="flex justify-between font-mono text-11 uppercase tracking-widest border-t border-ink pt-3 mt-1">
              <span className="text-ink-soft">MODEL TIME (SUM OF CALLS)</span>
              <span className="font-bold text-ink">
                {((traceTotals ? traceTotals.latencyMs : meter.latencyMs) / 1000).toFixed(1)}s
              </span>
            </div>

            <div className="flex justify-between font-mono text-11 uppercase tracking-widest border-t border-ink pt-3">
              <span className="text-ink-soft">Cost Est.</span>
              <span className="font-bold text-ink">
                {meter.costUsd > 0 ? `$${meter.costUsd.toFixed(3)}` : "n/a (local model)"}
              </span>
            </div>
            <div className="flex justify-between font-mono text-11 uppercase tracking-widest border-t border-ink pt-3">
              <span className="text-ink-soft">Elapsed</span>
              <span className="font-bold text-ink">
                {traceTotals?.elapsedMs !== null && traceTotals?.elapsedMs !== undefined
                  ? `${(traceTotals.elapsedMs / 1000).toFixed(1)}s`
                  : "-"}
              </span>
            </div>
            {traceTotals &&
              Object.entries(traceTotals.stages)
                .filter(
                  ([stage, metrics]) =>
                    !(
                      stage.toLowerCase() === "chat" &&
                      Number((metrics.durationMs / 1000).toFixed(1)) === 0 &&
                      metrics.tokensUsed === 0
                    ),
                )
                .map(([stage, metrics]) => (
                  <div
                    key={stage}
                    className="flex justify-between gap-2 font-mono text-10 border-t border-ink pt-2"
                  >
                    <span className="text-ink-soft">{stage}</span>
                    <span className="font-bold text-ink">
                      {metrics.durationKnown
                        ? `${(metrics.durationMs / 1000).toFixed(1)}s`
                        : "-"}{" "}
                      · {metrics.tokensUsed} tokens
                    </span>
                  </div>
                ))}
          </div>

          {/* Intake Interviewer Box */}
          <div className="border-2 border-ink p-6 bg-surface flex flex-col gap-4 shadow-hard">
            <div className="flex justify-between items-center">
              <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
                Intake Notes
              </span>
            </div>
            <div className="border border-ink p-3 bg-paper font-mono text-11 flex flex-col gap-2">
              <span role="status" className="text-ink-soft">
                {intakeNote}
              </span>
              {intakeSource === "user" && intakeQuestions.length > 0 && (
                <ul aria-label="Intake questions and answers" className="flex flex-col gap-2">
                  {intakeQuestions.map(({ id, question }) => (
                    <li key={id} className="flex flex-col gap-1">
                      <span className="font-bold text-ink">Q: {question}</span>
                      <span className="text-ink-soft">
                        A: {intakeAnswers[id] || "No answer recorded."}
                      </span>
                    </li>
                  ))}
                </ul>
              )}
              {requirementsError ? (
                <span role="alert" className="text-ember-text">
                  Requirements could not be loaded: {requirementsError}
                </span>
              ) : requirementsSummary ? (
                requirementsSummary.assumptions?.length ? (
                  <ul className="list-disc pl-4 text-ink-soft">
                    {requirementsSummary.assumptions.map((assumption, idx) => (
                      <li key={idx}>{assumption}</li>
                    ))}
                  </ul>
                ) : (
                  <span className="text-ink-soft">No assumptions were recorded.</span>
                )
              ) : (
                <span className="text-ink-soft">Assumptions will appear after intake completes.</span>
              )}
            </div>
          </div>

          {/* Requirements Review Checkpoint */}
          <div className="border-2 border-ink p-6 bg-surface flex flex-col gap-4 shadow-hard">
            <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
              Requirements Checkpoint
            </span>
            <p className="font-mono text-11 text-ink-soft">
              {reviewRequirements !== true
                ? "Human review off, checkpoint skipped."
                : reqApproved
                ? "✓ Requirements approved by human reviewer."
                : (checkpoint?.paused || showCheckpoint)
                ? "⏸ Paused at checkpoint. Review synthesized requirements and approve to continue."
                : reviewRequirements === true
                  ? "Human review enabled. Review synthesized topics before agent generation."
                  : "Loading checkpoint settings..."}
            </p>

            {/* Checkpoint Requirements Details Drawer */}
            {checkpointReqs && showCheckpoint && (
              <div className="border border-ink p-3 bg-paper font-mono text-11 flex flex-col gap-2">
                <span className="font-bold text-ink uppercase">Synthesized Scope:</span>
                <span className="text-ink-soft">{checkpointReqs.scope || "Requirements"}</span>
                <span className="font-bold text-ink uppercase mt-1">Must Answer Topics:</span>
                <ul className="list-disc pl-4 text-ink-soft">
                  {(checkpointReqs.must_answer_topics || []).map((t, idx) => (
                    <li key={idx}>{t}</li>
                  ))}
                </ul>
              </div>
            )}

            {!reqApproved && (checkpoint?.paused || showCheckpoint) && (
              <>
                <div className="flex gap-2">
                  <Button
                    size="sm"
                    variant="primary"
                    onClick={() => {
                      void handleApproveCheckpoint();
                    }}
                    disabled={approving}
                    className="flex-1"
                  >
                    {approving ? "Approving..." : "Approve & Resume"}
                  </Button>
                  <Button
                    size="sm"
                    variant="secondary"
                    onClick={() => setShowCheckpoint(!showCheckpoint)}
                  >
                    {showCheckpoint ? "Collapse" : "Inspect"}
                  </Button>
                </div>
                {actionError && (
                  <div role="alert" className="border-2 border-ink p-3 font-mono text-11 text-ember-text">
                    {actionError}
                  </div>
                )}
              </>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
