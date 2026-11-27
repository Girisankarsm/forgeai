/**
 * Custom React hook for subscribing to Server-Sent Events (SSE) during a live build.
 */

import { useEffect, useState, useRef } from "react";
import type { StageBlock, StageBlockStatus } from "../ui/HeatRail";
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

const INITIAL_STAGES: StageBlock[] = [
  { id: "intake", label: "Intake", status: "pending" },
  { id: "ground", label: "Ground", status: "pending" },
  { id: "draft", label: "Draft", status: "pending" },
  { id: "tests", label: "Tests", status: "pending" },
  { id: "judge", label: "Judge", status: "pending" },
  { id: "critic", label: "Critic", status: "pending" },
  { id: "patch", label: "Patch", status: "pending" },
  { id: "report", label: "Report", status: "pending" },
];

export function useSSE(runId: string | null) {
  const [stages, setStages] = useState<StageBlock[]>(INITIAL_STAGES);
  const [logs, setLogs] = useState<LogLine[]>([]);
  const [meter, setMeter] = useState<MeterState>({
    tokensUsed: 0,
    tokensBudget: 50000,
    latencyMs: 0,
    costUsd: 0,
  });
  const [alert, setAlert] = useState<AlertState | null>(null);
  const [completed, setCompleted] = useState(false);
  const [connected, setConnected] = useState(false);
  const eventSourceRef = useRef<EventSource | null>(null);

  useEffect(() => {
    if (!runId) return;

    const es = new EventSource(`/api/builds/${runId}/stream`);
    eventSourceRef.current = es;

    es.onopen = () => {
      setConnected(true);
    };

    es.onerror = () => {
      setConnected(false);
    };

    es.addEventListener("stage", (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data as string) as {
          stage_id: string;
          status: StageBlockStatus;
        };
        setStages((prev) =>
          prev.map((s) => (s.id === data.stage_id ? { ...s, status: data.status } : s)),
        );
      } catch (err) {
        console.error("Error parsing stage event:", err);
      }
    });

    es.addEventListener("log", (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data as string) as {
          id: string;
          level: "info" | "warn" | "error" | "debug";
          text: string;
        };
        setLogs((prev) => [...prev, data]);
      } catch (err) {
        console.error("Error parsing log event:", err);
      }
    });

    es.addEventListener("meter", (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data as string) as {
          tokens_used: number;
          tokens_budget: number;
          latency_ms: number;
          cost_estimate_usd?: number;
        };
        setMeter({
          tokensUsed: data.tokens_used,
          tokensBudget: data.tokens_budget,
          latencyMs: data.latency_ms,
          costUsd: data.cost_estimate_usd ?? 0,
        });
      } catch (err) {
        console.error("Error parsing meter event:", err);
      }
    });

    es.addEventListener("alert", (e: MessageEvent) => {
      try {
        const data = JSON.parse(e.data as string) as AlertState;
        setAlert(data);
      } catch (err) {
        console.error("Error parsing alert event:", err);
      }
    });

    es.addEventListener("complete", () => {
      setCompleted(true);
      es.close();
    });

    return () => {
      es.close();
    };
  }, [runId]);

  return { stages, logs, meter, alert, completed, connected };
}
