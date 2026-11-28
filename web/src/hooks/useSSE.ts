/**
 * Custom React hook for subscribing to Server-Sent Events (SSE) during a live build.
 */

import { useEffect, useState, useRef } from "react";
import { API_BASE } from "../api/client";
import type { StageBlock } from "../ui/HeatRail";
import type { LogLine } from "../ui/LogPane";

export interface MeterState {
  tokensUsed: number;
  tokensBudget: number;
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
  return ["done", "current", "pending", "failed", "skipped"].includes(String(value));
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

const STAGE_ID_MAP: Record<string, string> = {
  intake: "intake",
  groundability: "groundability",
  generator: "generator",
  eval_generator: "eval_generator",
  optimizer: "optimizer",
};

export function useSSE(runId: string | null) {
  const [stages, setStages] = useState<StageBlock[]>(INITIAL_STAGES);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [meter, setMeter] = useState<MeterState>({
    tokensUsed: 0,
    tokensBudget: 200000,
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
  const [failedReason, setFailedReason] = useState<string | null>(null);
  const [agentName, setAgentName] = useState<string | null>(null);
  const eventSourceRef = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!runId) return;

    // Pre-populate initial stages from disk / run status if available
    fetch(`${API_BASE}/runs/${runId}`)
      .then((res) => (res.ok ? res.json() : null))
      .then((data: unknown) => {
        if (!data || typeof data !== "object") return;
        const d = data as Record<string, unknown>;

        // Canonical status — single source of truth
        const status = typeof d.status === "string" ? d.status : "pending";
        setRunStatus(status);

        if (typeof d.agent_name === "string" && d.agent_name) {
          setAgentName(d.agent_name);
        }

        if (Array.isArray(d.stages)) {
          setStages((prev) =>
            prev.map((s) => {
              const matched = (d.stages as Array<Record<string, unknown>>).find(
                (item) => item.name === s.id,
              );
              if (matched && isStageStatus(matched.status)) {
                return { ...s, status: matched.status as StageBlock["status"] };
              }
              return s;
            }),
          );
        }

        // Derive completed/failed from canonical status
        if (status === "failed" || status === "blocked" || status === "cancelled") {
          setFailed(true);
          setCompleted(false);
          if (typeof d.failed_stage === "string") setFailedStage(d.failed_stage);
          if (typeof d.failed_reason === "string") setFailedReason(d.failed_reason);
        } else if (status === "completed" || status === "completed_with_warnings") {
          setCompleted(true);
          setFailed(false);
        }
      })
      .catch(() => {});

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

    const getStageId = (data: EventData): string | null => {
      const stageKey =
        typeof data.stage === "string"
          ? data.stage
          : typeof data.stage_id === "string"
            ? data.stage_id
            : null;
      return stageKey ? STAGE_ID_MAP[stageKey] || stageKey : null;
    };

    // Stage Started event from Orchestrator
    es.addEventListener("stage_started", (e: MessageEvent) => {
      const data = parseData(e);
      const targetId = getStageId(data);
      setStages((prev) =>
        prev.map((s) => {
          if (s.id === targetId) return { ...s, status: "current" };
          return s;
        }),
      );
    });

    // Stage Done event from Orchestrator
    es.addEventListener("stage_done", (e: MessageEvent) => {
      const data = parseData(e);
      const targetId = getStageId(data);
      setStages((prev) =>
        prev.map((s) => (s.id === targetId ? { ...s, status: "done" } : s)),
      );
    });

    // Stage Failed event from Orchestrator
    es.addEventListener("stage_failed", (e: MessageEvent) => {
      const data = parseData(e);
      const stageKey =
        typeof data.stage === "string"
          ? data.stage
          : typeof data.stage_id === "string"
            ? data.stage_id
            : "unknown";
      const targetId = getStageId(data);
      setStages((prev) =>
        prev.map((s) => (s.id === targetId ? { ...s, status: "failed" } : s)),
      );
      setFailed(true);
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
    es.addEventListener("stage_skipped", (e: MessageEvent) => {
      const data = parseData(e);
      const targetId = getStageId(data);
      setStages((prev) =>
        prev.map((s) => (s.id === targetId ? { ...s, status: "skipped" } : s)),
      );
    });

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
      const targetId = getStageId(data);
      const status = data.status;
      if (targetId && isStageStatus(status)) {
        setStages((prev) =>
          prev.map((s) => (s.id === targetId ? { ...s, status } : s)),
        );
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
    const handleFinished = (e: MessageEvent) => {
      const data = parseData(e);
      const status = typeof data.status === "string" ? data.status : "";
      if (
        status === "failed" ||
        status === "blocked" ||
        status === "cancelled" ||
        data.blocked === true
      ) {
        setFailed(true);
        setCompleted(false);
        setRunStatus(status || "failed");
        if (typeof data.failed_stage === "string") setFailedStage(data.failed_stage);
        if (typeof data.failed_reason === "string") setFailedReason(data.failed_reason);
      } else if (status === "completed_with_warnings") {
        setCompleted(true);
        setFailed(false);
        setRunStatus("completed_with_warnings");
      } else {
        setCompleted(true);
        setFailed(false);
        setRunStatus("completed");
      }
      es.close();
    };

    es.addEventListener("run_finished", handleFinished);
    es.addEventListener("complete", handleFinished);

    return () => {
      es.close();
    };
  }, [runId]);

  return { stages, logs, meter, alert, checkpoint, completed, failed, connected, runStatus, failedStage, failedReason, agentName };
}
