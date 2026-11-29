import React, { createContext, useContext, useEffect, useState, useCallback } from "react";
import { API_BASE } from "../api/client";
import { fetchJson, isJsonObject, jsonNumber, jsonString } from "../api/json";

export interface PinnedRun {
  runId: string;
  agentName?: string;
  status?: string;
  score?: number;
  openedAt: number;
}

export interface RunContextValue {
  activeRunId: string | null;
  pinnedRuns: PinnedRun[];
  activeRunMeta: PinnedRun | null;
  setActiveRunId: (runId: string | null) => void;
  closeRun: (runId: string) => boolean;
  pinRun: (run: Partial<PinnedRun> & { runId: string }) => void;
  updateRunMeta: (runId: string, meta: Partial<PinnedRun>) => void;
}

const STORAGE_KEY_ACTIVE = "forge.activeRun";
const STORAGE_KEY_PINNED = "forge.pinnedRuns";
export const STORAGE_KEY_PENDING_INTAKE = "forgeai.pendingIntakeRun";
const MAX_PINNED = 5;

function safeGetStorage<T>(key: string, fallback: T): T {
  try {
    if (typeof window === "undefined" || !window.localStorage) return fallback;
    const raw = window.localStorage.getItem(key);
    if (!raw) return fallback;
    return JSON.parse(raw) as T;
  } catch (err) {
    console.warn(`[RunContext] Failed to parse localStorage key "${key}":`, err);
    try {
      window.localStorage?.removeItem(key);
    } catch {
      // ignore
    }
    return fallback;
  }
}

function safeSetStorage(key: string, value: unknown): void {
  try {
    if (typeof window === "undefined" || !window.localStorage) return;
    window.localStorage.setItem(key, JSON.stringify(value));
  } catch (err) {
    console.warn(`[RunContext] Failed to write localStorage key "${key}":`, err);
  }
}

const RunContext = createContext<RunContextValue | null>(null);

export function RunProvider({ children }: { children: React.ReactNode }) {
  const [activeRunId, setActiveRunIdState] = useState<string | null>(() => {
    const saved = safeGetStorage<{ runId?: string } | null>(STORAGE_KEY_ACTIVE, null);
    return saved?.runId ?? null;
  });

  const [pinnedRuns, setPinnedRuns] = useState<PinnedRun[]>(() => {
    const saved = safeGetStorage<PinnedRun[]>(STORAGE_KEY_PINNED, []);
    return Array.isArray(saved) ? saved.slice(0, MAX_PINNED) : [];
  });

  // Keep localStorage in sync when activeRunId changes
  const setActiveRunId = useCallback((id: string | null) => {
    setActiveRunIdState(id);
    if (id) {
      safeSetStorage(STORAGE_KEY_ACTIVE, { runId: id, openedAt: Date.now() });
      setPinnedRuns((prev) => {
        const existing = prev.find((p) => p.runId === id);
        let updated: PinnedRun[];
        if (existing) {
          updated = [existing, ...prev.filter((p) => p.runId !== id)];
        } else {
          updated = [{ runId: id, openedAt: Date.now() }, ...prev].slice(0, MAX_PINNED);
        }
        safeSetStorage(STORAGE_KEY_PINNED, updated);
        return updated;
      });
    } else {
      try {
        window.localStorage?.removeItem(STORAGE_KEY_ACTIVE);
      } catch {
        // ignore
      }
    }
  }, []);

  const pinRun = useCallback((run: Partial<PinnedRun> & { runId: string }) => {
    setPinnedRuns((prev) => {
      const existing = prev.find((p) => p.runId === run.runId);
      const entry: PinnedRun = {
        runId: run.runId,
        agentName: run.agentName ?? existing?.agentName,
        status: run.status ?? existing?.status,
        score: run.score ?? existing?.score,
        openedAt: existing?.openedAt ?? Date.now(),
      };
      const filtered = prev.filter((p) => p.runId !== run.runId);
      const updated = [entry, ...filtered].slice(0, MAX_PINNED);
      safeSetStorage(STORAGE_KEY_PINNED, updated);
      return updated;
    });
  }, []);

  const updateRunMeta = useCallback((runId: string, meta: Partial<PinnedRun>) => {
    setPinnedRuns((prev) => {
      const updated = prev.map((p) => {
        if (p.runId !== runId) return p;
        return { ...p, ...meta };
      });
      safeSetStorage(STORAGE_KEY_PINNED, updated);
      return updated;
    });
  }, []);

  const closeRun = useCallback(
    (runIdToClose: string): boolean => {
      const filtered = pinnedRuns.filter((p) => p.runId !== runIdToClose);
      safeSetStorage(STORAGE_KEY_PINNED, filtered);
      setPinnedRuns(filtered);

      if (activeRunId === runIdToClose) {
        setActiveRunIdState(null);
        try {
          window.localStorage?.removeItem(STORAGE_KEY_ACTIVE);
        } catch {
          // Storage may be unavailable in restricted browser contexts.
        }
        try {
          if (window.sessionStorage?.getItem(STORAGE_KEY_PENDING_INTAKE) === runIdToClose) {
            window.sessionStorage.removeItem(STORAGE_KEY_PENDING_INTAKE);
          }
        } catch {
          // Session storage may be unavailable in restricted browser contexts.
        }
      }
      return true;
    },
    [activeRunId, pinnedRuns],
  );

  const pinnedRunIds = pinnedRuns.map((run) => run.runId).join(",");

  useEffect(() => {
    if (!pinnedRunIds) return;
    let cancelled = false;
    const sources: EventSource[] = [];
    const runIds = pinnedRunIds.split(",");

    const refresh = (runId: string) => {
      fetchJson(`${API_BASE}/runs/${runId}`)
        .then((data) => {
          if (!isJsonObject(data) || cancelled) return;
          const state = isJsonObject(data.state) ? data.state : {};
          const agentName = jsonString(
            data.agent_name,
            jsonString(state.agent_name, jsonString(state.name, "Agent")),
          );
          const status = jsonString(data.status, "pending");
          updateRunMeta(runId, { agentName, status });
        })
        .catch((error: unknown) => {
          console.warn(`Could not load run metadata for ${runId}:`, error);
        });
    };

    for (const runId of runIds) {
      refresh(runId);
      if (typeof EventSource === "undefined") continue;
      const source = new EventSource(`${API_BASE}/runs/${runId}/events`);
      const refreshFromServer = () => refresh(runId);
      for (const eventName of [
        "stage_started",
        "stage_done",
        "stage_failed",
        "stage_skipped",
        "checkpoint_paused",
        "checkpoint_resumed",
        "run_finished",
        "run_cancelled",
      ]) {
        source.addEventListener(eventName, refreshFromServer);
      }
      sources.push(source);
    }

    for (const runId of runIds) {
      fetchJson(`${API_BASE}/runs/${runId}/scorecard`)
        .then((scorecard) => {
          if (!isJsonObject(scorecard) || cancelled) return;
          const score = jsonNumber(scorecard.final_score, Number.NaN);
          if (Number.isFinite(score)) updateRunMeta(runId, { score });
        })
        .catch((error: unknown) => {
          console.warn(`Could not load run scorecard for ${runId}:`, error);
        });
    }

    return () => {
      cancelled = true;
      sources.forEach((source) => source.close());
    };
  }, [pinnedRunIds, updateRunMeta]);

  const activeRunMeta = pinnedRuns.find((p) => p.runId === activeRunId) || null;

  return (
    <RunContext.Provider
      value={{
        activeRunId,
        pinnedRuns,
        activeRunMeta,
        setActiveRunId,
        closeRun,
        pinRun,
        updateRunMeta,
      }}
    >
      {children}
    </RunContext.Provider>
  );
}

const defaultRunContextValue: RunContextValue = {
  activeRunId: null,
  pinnedRuns: [],
  activeRunMeta: null,
  setActiveRunId: () => {},
  closeRun: () => false,
  pinRun: () => {},
  updateRunMeta: () => {},
};

export function useActiveRun(): RunContextValue {
  const ctx = useContext(RunContext);
  return ctx || defaultRunContextValue;
}
