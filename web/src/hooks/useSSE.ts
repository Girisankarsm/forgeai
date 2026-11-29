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

export interface IntakeQuestion {
  id: string;
  question: string;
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

const STAGE_PROGRESS_EVENTS = new Set(["stage_started", "stage_done", "stage_skipped"]);

function stageIndex(stage: string): number {
  return INITIAL_STAGES.findIndex((item) => item.id === stage);
}

function traceEventDetails(value: unknown): {
  event: string;
  stage: string;
  data: EventData;
} | null {
  if (!isEventData(value)) return null;
  const data = isEventData(value.data) ? value.data : value;
  const event = typeof value.event === "string" ? value.event : "";
  const stage =
    typeof data.stage === "string"
      ? data.stage
      : typeof data.stage_id === "string"
        ? data.stage_id
        : "";
  return event && stage ? { event, stage, data } : null;
}

function latestStageFailure(
  events: unknown[],
  runStatus: string,
  failedStage: string | null,
  failedReason: string | null,
  stages: StageBlock[],
): { stage: string; alert: AlertState } | null {
  const allStagesComplete =
    stages.length > 0 &&
    stages.every((stage) => ["done", "degraded", "skipped"].includes(stage.status));
  if (
    runStatus === "completed" ||
    runStatus === "completed_with_warnings" ||
    allStagesComplete
  ) {
    return null;
  }

  let failure: { stage: string; message: string } | null = null;
  let failureCleared = false;
  for (const value of events) {
    const details = traceEventDetails(value);
    if (!details) continue;
    if (details.event === "stage_failed") {
      failure = {
        stage: details.stage,
        message:
          typeof details.data.error === "string" && details.data.error.trim()
            ? details.data.error
            : "",
      };
      failureCleared = false;
    } else if (STAGE_PROGRESS_EVENTS.has(details.event)) {
      const progressAfterFailure = (stage: string) =>
        details.stage === stage ||
        (stageIndex(details.stage) > stageIndex(stage) && stageIndex(stage) >= 0);
      if (failure && progressAfterFailure(failure.stage)) {
        failure = null;
        failureCleared = true;
      } else if (!failure && failedStage && progressAfterFailure(failedStage)) {
        failureCleared = true;
      }
    }
  }

  if (failure && (!failedStage || runStatus !== "failed" || failure.stage === failedStage)) {
    return {
      stage: failure.stage,
      alert: {
        level: "error",
        title: `Stage ${failure.stage} Failed`,
        message: failure.message || failedReason || "Stage execution encountered an unhandled error.",
      },
    };
  }

  if (runStatus === "failed" && failedStage && !failureCleared) {
    return {
      stage: failedStage,
      alert: {
        level: "error",
        title: `Stage ${failedStage} Failed`,
        message: failedReason || "Stage execution encountered an unhandled error.",
      },
    };
  }
  return null;
}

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
  const [stageFailure, setStageFailure] = useState<{
    stage: string;
    alert: AlertState;
  } | null>(null);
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
  const [intakeQuestions, setIntakeQuestions] = useState<IntakeQuestion[]>([]);
  const [intakeAnswers, setIntakeAnswers] = useState<Record<string, string>>({});
  const eventSourceRef = useRef<EventSource | null>(null);
  const liveStageEventsRef = useRef<unknown[]>([]);

  useEffect(() => {
    if (!runId) return;

    liveStageEventsRef.current = [];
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

    let syncVersion = 0;
    const syncRunState = async () => {
      const version = ++syncVersion;
      const response = await fetch(`${API_BASE}/runs/${runId}`);
      if (!response.ok) throw new Error(`Run status request failed (${response.status}).`);
      const payload: unknown = await response.json();
      if (!isEventData(payload)) return;
      const runState = isEventData(payload.state) ? payload.state : {};
      const status = typeof payload.status === "string" ? payload.status : "queued";
      const failedStageValue =
        typeof payload.failed_stage === "string" ? payload.failed_stage : null;
      const failedReasonValue =
        typeof payload.failed_reason === "string" ? payload.failed_reason : null;
      const budgetTokens = payload.budget_tokens;
      if (typeof budgetTokens === "number" && budgetTokens > 0) {
        setMeter((previous) => ({ ...previous, tokensBudget: budgetTokens }));
      }
      const traceResponse = await fetch(`${API_BASE}/runs/${runId}/trace`);
      let traceEvents: unknown[] = [];
      if (traceResponse.ok) {
        const tracePayload: unknown = await traceResponse.json();
        traceEvents = Array.isArray(tracePayload) ? tracePayload : [];
      } else {
        console.warn(`Could not load persisted run events (${traceResponse.status}).`);
      }
      if (version !== syncVersion) return;

      const persistedEventIds = new Set(
        traceEvents
          .filter(isEventData)
          .map((event) => event.id)
          .filter((id): id is string => typeof id === "string" && id.length > 0),
      );
      const orderedEvents = [
        ...traceEvents,
        ...liveStageEventsRef.current.filter((event) => {
          if (!isEventData(event) || typeof event.id !== "string" || !event.id) return true;
          return !persistedEventIds.has(event.id);
        }),
      ];
      setRunStatus(status);
      setFailed(status === "failed");
      setCompleted(status === "completed" || status === "completed_with_warnings");
      setFailedStage(failedStageValue);
      setFailedReasonCode(
        typeof payload.failed_reason_code === "string" ? payload.failed_reason_code : null,
      );
      setFailedReason(failedReasonValue);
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
      setIntakeQuestions(
        Array.isArray(payload.intake_questions)
          ? payload.intake_questions.filter(
              (item): item is IntakeQuestion =>
                isEventData(item) &&
                typeof item.id === "string" &&
                typeof item.question === "string",
            )
          : [],
      );
      const rawAnswers = isEventData(payload.intake_answers) ? payload.intake_answers : {};
      setIntakeAnswers(
        Object.fromEntries(
          Object.entries(rawAnswers).filter(
            (entry): entry is [string, string] => typeof entry[1] === "string",
          ),
        ),
      );
      const rawStages: unknown[] = Array.isArray(payload.stages)
        ? payload.stages
        : Array.isArray(runState.stages)
          ? runState.stages
          : [];
      const currentStage =
        typeof runState.current_stage === "string"
          ? runState.current_stage
          : typeof payload.current_stage === "string"
            ? payload.current_stage
            : null;
      const currentStageId =
        currentStage && stageIndex(currentStage) >= 0
          ? currentStage
          : INITIAL_STAGES.find((stage) =>
              rawStages.some(
                (item) =>
                  isEventData(item) &&
                  item.name === stage.id &&
                  (item.status === "running" || item.status === "current"),
              ),
            )?.id;
      const nextStages = INITIAL_STAGES.map((stage) => {
        const matched = rawStages.find(
          (item): item is EventData => isEventData(item) && item.name === stage.id,
        );
        const serverStatus = matched?.status;
        const statusFromServer =
          serverStatus === "running"
            ? "current"
            : isStageStatus(serverStatus)
              ? serverStatus
              : null;
        const nextStatus =
          currentStageId === stage.id && (status === "running" || status === "paused")
            ? "current"
            : currentStageId && statusFromServer === "current"
              ? stageIndex(stage.id) < stageIndex(currentStageId)
                ? "done"
                : "pending"
              : statusFromServer ?? "pending";
        const reason =
          typeof matched?.degradation_reason === "string"
            ? matched.degradation_reason
            : typeof matched?.error === "string"
              ? matched.error
              : undefined;
        return { ...stage, status: nextStatus, reason };
      });
      setStages(nextStages);
      setStageFailure(
        latestStageFailure(
          orderedEvents,
          status,
          failedStageValue,
          failedReasonValue,
          nextStages,
        ),
      );
    };

    void syncRunState().catch((error: unknown) => {
      console.warn("Could not load canonical run status:", error);
    });

    const refreshCanonicalState = () => {
      void syncRunState().catch((error: unknown) => {
        console.warn("Could not refresh canonical run status:", error);
      });
    };

    const handleStageProgress = (eventName: string) => (e: MessageEvent) => {
      const data = parseData(e);
      const stage =
        typeof data.stage === "string"
          ? data.stage
          : typeof data.stage_id === "string"
            ? data.stage_id
            : "";
      liveStageEventsRef.current = [
        ...liveStageEventsRef.current,
        { id: e.lastEventId, event: eventName, data },
      ];
      const progressStatus =
        eventName === "stage_started"
          ? "current"
          : eventName === "stage_done"
            ? data.degradation_reason
              ? "degraded"
              : "done"
            : "skipped";
      if (stageIndex(stage) >= 0) {
        setStages((previous) =>
          previous.map((item) => {
            if (item.id === stage) return { ...item, status: progressStatus };
            if (eventName !== "stage_started") return item;
            if (item.status === "current") {
              return {
                ...item,
                status: stageIndex(item.id) < stageIndex(stage) ? "done" : "pending",
              };
            }
            if (stageIndex(item.id) > stageIndex(stage)) return { ...item, status: "pending" };
            return item;
          }),
        );
      }
      setStageFailure((previous) => {
        if (
          !previous ||
          (stage !== previous.stage &&
            !(stageIndex(stage) > stageIndex(previous.stage) && stageIndex(previous.stage) >= 0))
        ) {
          return previous;
        }
        return null;
      });
      refreshCanonicalState();
    };

    es.addEventListener("stage_started", handleStageProgress("stage_started"));
    es.addEventListener("stage_done", handleStageProgress("stage_done"));
    es.addEventListener("stage_skipped", handleStageProgress("stage_skipped"));

    // Stage Failed event from Orchestrator
    es.addEventListener("stage_failed", (e: MessageEvent) => {
      const data = parseData(e);
      const stageKey =
        typeof data.stage === "string"
          ? data.stage
          : typeof data.stage_id === "string"
            ? data.stage_id
            : "unknown";
      liveStageEventsRef.current = [
        ...liveStageEventsRef.current,
        { id: e.lastEventId, event: "stage_failed", data },
      ];
      setStageFailure({
        stage: stageKey,
        alert: {
          level: "error",
          title: `Stage ${stageKey} Failed`,
          message:
            typeof data.error === "string" && data.error.trim()
              ? data.error
              : "Stage execution encountered an unhandled error.",
        },
      });
      refreshCanonicalState();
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
    intakeQuestions,
    intakeAnswers,
    alert: stageFailure?.alert ?? alert,
  };
}
