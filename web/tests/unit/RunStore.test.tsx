import { describe, it, expect, beforeEach, vi } from "vitest";
import { renderHook, act } from "@testing-library/react";
import React from "react";
import { RunProvider, useActiveRun } from "../../src/context/RunContext";

// In-memory mock for localStorage
const storageMock = (() => {
  let store: Record<string, string> = {};
  return {
    getItem: (key: string) => store[key] ?? null,
    setItem: (key: string, value: string) => {
      store[key] = String(value);
    },
    removeItem: (key: string) => {
      delete store[key];
    },
    clear: () => {
      store = {};
    },
  };
})();

Object.defineProperty(window, "localStorage", {
  value: storageMock,
  writable: true,
});

describe("Run Store & Active Run Context", () => {
  beforeEach(() => {
    window.localStorage.clear();
    vi.restoreAllMocks();
  });

  const wrapper = ({ children }: { children: React.ReactNode }) => (
    <RunProvider>{children}</RunProvider>
  );

  it("does not restore an active run from localStorage on app start", () => {
    window.localStorage.setItem(
      "forge.activeRun",
      JSON.stringify({ runId: "run_stored_123", openedAt: 123456789 })
    );

    const { result } = renderHook(() => useActiveRun(), { wrapper });
    expect(result.current.activeRunId).toBeNull();
  });

  it("handles corrupt localStorage value safely without throwing", () => {
    window.localStorage.setItem("forge.activeRun", "{invalid-json-data");
    const warnSpy = vi.spyOn(console, "warn").mockImplementation(() => {});

    const { result } = renderHook(() => useActiveRun(), { wrapper });
    expect(result.current.activeRunId).toBeNull();
    warnSpy.mockRestore();
  });

  it("sets active run and persists to localStorage", () => {
    const { result } = renderHook(() => useActiveRun(), { wrapper });

    act(() => {
      result.current.setActiveRunId("run_new_456");
    });

    expect(result.current.activeRunId).toBe("run_new_456");
    expect(JSON.parse(window.localStorage.getItem("forge.activeRun") || "{}")).toEqual(
      expect.objectContaining({ runId: "run_new_456" }),
    );
  });

  it("replaces active run and maintains pinned tabs up to 5", () => {
    const { result } = renderHook(() => useActiveRun(), { wrapper });

    act(() => {
      result.current.setActiveRunId("run_1");
      result.current.setActiveRunId("run_2");
      result.current.setActiveRunId("run_3");
      result.current.setActiveRunId("run_4");
      result.current.setActiveRunId("run_5");
      result.current.setActiveRunId("run_6");
    });

    expect(result.current.activeRunId).toBe("run_6");
    expect(result.current.pinnedRuns.length).toBeLessThanOrEqual(5);
    expect(result.current.pinnedRuns[0].runId).toBe("run_6");
  });

  it("closes active run and clears selection even when other runs remain pinned", () => {
    const { result } = renderHook(() => useActiveRun(), { wrapper });

    act(() => {
      result.current.setActiveRunId("run_a");
      result.current.setActiveRunId("run_b");
    });

    expect(result.current.activeRunId).toBe("run_b");

    act(() => {
      result.current.closeRun("run_b");
    });

    expect(result.current.activeRunId).toBeNull();
    expect(result.current.pinnedRuns.map((run) => run.runId)).toEqual(["run_a"]);
    expect(window.localStorage.getItem("forge.activeRun")).toBeNull();
  });

  it("clears a matching pending-intake session key when closing its run", () => {
    window.sessionStorage.setItem("forgeai.pendingIntakeRun", "run_stale");
    const { result } = renderHook(() => useActiveRun(), { wrapper });

    act(() => {
      result.current.setActiveRunId("run_stale");
    });
    act(() => {
      result.current.closeRun("run_stale");
    });

    expect(window.sessionStorage.getItem("forgeai.pendingIntakeRun")).toBeNull();
    expect(window.localStorage.getItem("forge.activeRun")).toBeNull();
  });

  it("clears a matching pending-intake key even when the closed run is not active", () => {
    window.sessionStorage.setItem("forgeai.pendingIntakeRun", "run_stale");
    const { result } = renderHook(() => useActiveRun(), { wrapper });

    act(() => {
      result.current.closeRun("run_stale");
    });

    expect(window.sessionStorage.getItem("forgeai.pendingIntakeRun")).toBeNull();
  });
});
