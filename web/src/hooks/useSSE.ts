/**
 * Custom React hook for subscribing to Server-Sent Events (SSE) during a live build.
 */

import { useEffect, useState, useRef } from "react";
import { API_BASE } from "../api/client";
import type { StageBlock } from "../ui/HeatRail";
import type { LogLine } from "../ui/LogPane";

export interface MeterState {
  tokensUsed: number;
  tokensBudget: number | null;
  latencyMs: number;
  costUsd: number;
}

export interface AlertState {
  level: "warn" | "error" | "info";
  title: string;
  message: string;
}

export interface CheckpointData {
  paused: boolean;
  stage?: string;
  requirements?: Record<string, unknown>;
}

type EventData = Record<string, unknown>;

function isEventData(value: unknown): value is EventData {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function isStageStatus(value: unknown): value is StageBlock["status"] {
  return ["done", "current", "pending", "failed", "skipped", "degraded"].includes(
    String(value),
  );
}

function isLogLevel(value: unknown): value is LogLine["level"] {
  return value === "info" || value === "warn" || value === "error" || value === "debug";
}

const INITIAL_STAGES: StageBlock[] = [
  { id: "intake", label: "Intake", status: "pending" },
  { id: "groundability", label: "Groundability", status: "pending" },
  { id: "generator", label: "Agent Generator", status: "pending" },
  { id: "eval_generator", label: "Eval Generator", status: "pending" },
  { id: "optimizer", label: "Judge & Optimizer", status: "pending" },
];

export function useSSE(runId: string | null) {
  const [stages, setStages] = useState<StageBlock[]>(INITIAL_STAGES);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [meter, setMeter] = useState<MeterState>({
    tokensUsed: 0,
    tokensBudget: null,
    latencyMs: 0,
    costUsd: 0,
  });
  const [alert, setAlert] = useState<AlertState | null>(null);
  const [checkpoint, setCheckpoint] = useState<CheckpointData | null>(null);
  const [completed, setCompleted] = useState(false);
  const [failed, setFailed] = useState(false);
  const [connected, setConnected] = useState(false);
  // Expose canonical status string and failure details from the API
  const [runStatus, setRunStatus] = useState<string>("pending");
  const [failedStage, setFailedStage] = useState<string | null>(null);
  const [failedReasonCode, setFailedReasonCode] = useState<string | null>(null);
  const [failedReason, setFailedReason] = useState<string | null>(null);
  const [agentName, setAgentName] = useState<string | null>(null);
  const [reviewRequirements, setReviewRequirements] = useState<boolean | null>(null);
  const [intakeSource, setIntakeSource] = useState<string | null>(null);
  const [intakeQuestionCount, setIntakeQuestionCount] = useState<number | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!runId) return;

    setMeter((previous) => ({ ...previous, tokensBudget: null }));
    const es = new EventSource(`${API_BASE}/runs/${runId}/events`);
    eventSourceRef.current = es;

    es.onopen = () => {
      setConnected(true);
    };

    es.onerror = () => {
      setConnected(false);
    };

    // Generic parse helper
    const parseData = (e: MessageEvent): EventData => {
      if (!e.data) return {};
      try {
        const parsed: unknown = typeof e.data === "string" ? JSON.parse(e.data) : e.data;
        return isEventData(parsed) ? parsed : {};
      } catch {
        return { msg: String(e.data) };
      }
    };

    const syncRunState = async () => {
      const response = await fetch(`${API_BASE}/runs/${runId}`);
      if (!response.ok) throw new Error(`Run status request failed (${response.status}).`);
      const payload: unknown = await response.json();
      if (!isEventData(payload)) return;
      const status = typeof payload.status === "string" ? payload.status : "queued";
      setRunStatus(status);
      setFailed(status === "failed");
      setCompleted(status === "completed" || status === "completed_with_warnings");
      setFailedStage(typeof payload.failed_stage === "string" ? payload.failed_stage : null);
      setFailedReasonCode(
        typeof payload.failed_reason_code === "string" ? payload.failed_reason_code : null,
      );
      setFailedReason(typeof payload.failed_reason === "string" ? payload.failed_reason : null);
      setAgentName(typeof payload.agent_name === "string" ? payload.agent_name : null);
      setReviewRequirements(
        typeof payload.review_requirements === "boolean" ? payload.review_requirements : null,
      );
      setIntakeSource(
        typeof payload.intake_source === "string" ? payload.intake_source : null,
      );
      setIntakeQuestionCount(
        typeof payload.intake_question_count === "number"
          ? payload.intake_question_count
          : null,
      );
      const budgetTokens = payload.budget_tokens;
      if (typeof budgetTokens === "number" && budgetTokens > 0) {
        setMeter((previous) => ({ ...previous, tokensBudget: budgetTokens }));
      }
      const rawStages: unknown[] = Array.isArray(payload.stages) ? payload.stages : [];
      if (rawStages.length > 0) {
        setStages((previous) =>
          previous.map((stage) => {
            const matched = rawStages.find(
              (item): item is Record<string, unknown> =>
                isEventData(item) && item.name === stage.id,
            );
            if (!matched) return stage;
            const serverStatus = matched.status;
            const nextStatus =
              serverStatus === "running"
                ? "current"
                : isStageStatus(serverStatus)
                  ? serverStatus
                  : stage.status;
            const reason =
              typeof matched.degradation_reason === "string"
                ? matched.degradation_reason
                : typeof matched.error === "string"
                  ? matched.error
                  : undefined;
            return { ...stage, status: nextStatus, reason };
          }),
        );
      }
    };

    void syncRunState().catch((error: unknown) => {
      console.warn("Could not load canonical run status:", error);
    });

    const refreshCanonicalState = () => {
      void syncRunState().catch((error: unknown) => {
        console.warn("Could not refresh canonical run status:", error);
      });
    };

    // A retry starts a new stage after replaying the old failure event.
    es.addEventListener("stage_started", () => {
      setAlert((previous) => (previous?.level === "error" ? null : previous));
      refreshCanonicalState();
    });

    // Stage Done event from Orchestrator
    es.addEventListener("stage_done", refreshCanonicalState);

    // Stage Failed event from Orchestrator
    es.addEventListener("stage_failed", (e: MessageEvent) => {
      const data = parseData(e);
      const stageKey =
        typeof data.stage === "string"
          ? data.stage
          : typeof data.stage_id === "string"
            ? data.stage_id
            : "unknown";
      refreshCanonicalState();
      setAlert({
        level: "error",
        title: `Stage ${stageKey} Failed`,
        message:
          typeof data.error === "string"
            ? data.error
            : "Stage execution encountered an unhandled error.",
      });
    });

    // Stage Skipped event from Orchestrator (hash caching)
    es.addEventListener("stage_skipped", refreshCanonicalState);

    // Checkpoint Paused event
    es.addEventListener("checkpoint_paused", (e: MessageEvent) => {
      const data = parseData(e);
      const requirements = data.requirements;
      setCheckpoint({
        paused: true,
        stage: typeof data.stage === "string" ? data.stage : "intake",
        requirements: isEventData(requirements) ? requirements : undefined,
      });
    });

    // Legacy 'stage' event compatibility
    es.addEventListener("stage", (e: MessageEvent) => {
      const data = parseData(e);
      const status = data.status;
      if (isStageStatus(status)) {
        refreshCanonicalState();
      }
    });

    // Log events
    const handleLog = (e: MessageEvent) => {
      const data = parseData(e);
      const text = data.msg || data.text || JSON.stringify(data);
      const line: LogLine = {
        id: `log-${Date.now()}-${Math.random().toString(36).substring(2, 7)}`,
        level: isLogLevel(data.level) ? data.level : "info",
        text: typeof text === "string" ? text : JSON.stringify(text),
        ts: Date.now(),
      };
      setLogs((prev) => [...prev, line]);
    };

    es.addEventListener("log", handleLog);
    es.onmessage = handleLog;

    // Meter events
    es.addEventListener("meter", (e: MessageEvent) => {
      const data = parseData(e);
      setMeter((prev) => ({
        tokensUsed:
          typeof data.tokens_used === "number"
            ? data.tokens_used
            : typeof data.value === "number" && data.value > 1
              ? data.value
              : prev.tokensUsed,
        tokensBudget:
          typeof data.tokens_budget === "number" ? data.tokens_budget : prev.tokensBudget,
        latencyMs: typeof data.latency_ms === "number" ? data.latency_ms : prev.latencyMs,
        costUsd:
          typeof data.cost_estimate_usd === "number"
            ? data.cost_estimate_usd
            : prev.costUsd,
      }));
    });

    // Alert events
    es.addEventListener("alert", (e: MessageEvent) => {
      const data = parseData(e);
      const level = data.level;
      if (
        (level === "warn" || level === "error" || level === "info") &&
        typeof data.title === "string" &&
        typeof data.message === "string"
      ) {
        setAlert({
          level,
          title: data.title,
          message: data.message,
        });
      } else {
        handleLog(e);
      }
    });

    // Completion events
    const handleFinished = () => {
      refreshCanonicalState();
      es.close();
    };

    es.addEventListener("run_finished", handleFinished);
    es.addEventListener("run_cancelled", handleFinished);
    es.addEventListener("complete", handleFinished);

    return () => {
      es.close();
    };
  }, [runId]);

  return {
    stages,
    logs,
    meter,
    alert,
    checkpoint,
    completed,
    failed,
    connected,
    runStatus,
    failedStage,
    failedReasonCode,
    failedReason,
    agentName,
    reviewRequirements,
    intakeSource,
    intakeQuestionCount,
  };
}
