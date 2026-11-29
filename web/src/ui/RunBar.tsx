import { useState } from "react";
import { useNavigate, useLocation } from "react-router-dom";
import { useActiveRun } from "../context/RunContext";
import SourceBadge from "./SourceBadge";
import Button from "./Button";

export default function RunBar() {
  const { activeRunId, pinnedRuns, activeRunMeta, setActiveRunId, closeRun } = useActiveRun();
  const navigate = useNavigate();
  const location = useLocation();
  const [confirmingClose, setConfirmingClose] = useState(false);

  if (!activeRunId && pinnedRuns.length === 0) {
    return null;
  }

  const currentTab = location.pathname.split("/")[1] || "build";
  const status = activeRunMeta?.status || "pending";
  const isRunning = status === "running" || status === "paused";

  const handleClose = () => {
    if (isRunning) {
      setConfirmingClose(true);
      return;
    }
    executeClose();
  };

  const executeClose = () => {
    if (!activeRunId) return;
    closeRun(activeRunId);
    setConfirmingClose(false);
    navigate("/brief");
  };

  const handleSwitchRun = (targetRunId: string) => {
    setActiveRunId(targetRunId);
    const validTabs = ["build", "verdict", "diffs", "talk"];
    const tabToUse = validTabs.includes(currentTab) ? currentTab : "build";
    navigate(`/${tabToUse}/${targetRunId}`);
  };

  // Status color styles
  const getStatusBadge = () => {
    switch (status) {
      case "running":
        return (
          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-10 font-mono font-bold uppercase tracking-wider bg-[#FF4F00]/10 text-[#C23B00] border border-[#FF4F00]">
            <span className="w-1.5 h-1.5 rounded-full bg-[#FF4F00] animate-pulse" />
            RUNNING
          </span>
        );
      case "paused":
        return (
          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-10 font-mono font-bold uppercase tracking-wider bg-amber-500/10 text-amber-700 border border-amber-600">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
            PAUSED
          </span>
        );
      case "completed":
      case "finished":
        return (
          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-10 font-mono font-bold uppercase tracking-wider bg-emerald-500/10 text-emerald-700 border border-emerald-600">
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-500" />
            COMPLETED
          </span>
        );
      case "completed_with_warnings":
        return (
          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-10 font-mono font-bold uppercase tracking-wider bg-amber-500/10 text-amber-700 border border-amber-600">
            <span className="w-1.5 h-1.5 rounded-full bg-amber-500" />
            WARNINGS
          </span>
        );
      case "failed":
      case "blocked":
      case "cancelled":
        return (
          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-10 font-mono font-bold uppercase tracking-wider bg-rose-500/10 text-rose-700 border border-rose-600">
            <span className="w-1.5 h-1.5 rounded-full bg-rose-500" />
            {status.toUpperCase()}
          </span>
        );
      default:
        return (
          <span className="inline-flex items-center gap-1.5 px-2 py-0.5 text-10 font-mono font-bold uppercase tracking-wider bg-surface text-ink-soft border border-ink/20">
            {status.toUpperCase()}
          </span>
        );
    }
  };

  return (
    <div
      role="region"
      aria-label="Active Run Bar"
      className="w-full bg-surface border-b-2 border-ink px-4 py-2 flex flex-wrap items-center justify-between gap-3 text-12 font-mono"
    >
      {/* Pinned tabs & Active Run Identity */}
      <div className="flex items-center gap-3 flex-wrap">
        {/* Pinned run tabs */}
        {pinnedRuns.length > (activeRunId ? 1 : 0) && (
          <div className="flex items-center gap-1 pr-3 border-r border-ink/20">
            {pinnedRuns.map((p) => {
              const isActive = p.runId === activeRunId;
              return (
                <button
                  key={p.runId}
                  onClick={() => handleSwitchRun(p.runId)}
                  className={`px-2 py-1 text-10 font-mono font-bold uppercase border transition-colors ${
                    isActive
                      ? "bg-ink text-paper border-ink"
                      : "bg-paper text-ink hover:bg-surface border-ink/30"
                  }`}
                  title={`Switch to ${p.runId}`}
                >
                  {p.agentName ? p.agentName.slice(0, 10) : p.runId.slice(-6)}
                </button>
              );
            })}
          </div>
        )}

        {activeRunId && (
          <>
            <div className="flex items-center gap-2">
              <span className="font-bold text-ink tracking-wider">
                RUN: <span className="text-[#C23B00]">{activeRunId}</span>
              </span>
              {activeRunMeta?.agentName && (
                <span className="text-ink-soft hidden sm:inline">
                  · {activeRunMeta.agentName}
                </span>
              )}
            </div>

            {getStatusBadge()}

            {activeRunMeta?.score !== undefined && (
              <span
                className="inline-flex items-center px-2 py-0.5 text-10 font-bold border border-ink bg-paper"
                title={
                  activeRunMeta.score >= 0.95
                    ? "Suspiciously perfect: eval set may be small or easy"
                    : undefined
                }
              >
                SCORE: {(activeRunMeta.score * 100).toFixed(1)}%
              </span>
            )}

            <SourceBadge source="live" runId={activeRunId} />
          </>
        )}
      </div>

      {/* Right Actions: Close Run */}
      <div className="flex items-center gap-2">
        {activeRunId && confirmingClose ? (
          <div className="flex items-center gap-2 bg-rose-50 border border-rose-600 px-2 py-1">
            <span className="text-11 text-rose-800 font-bold">Close active run?</span>
            <button
              onClick={executeClose}
              className="px-2 py-0.5 text-10 font-bold uppercase bg-rose-600 text-white hover:bg-rose-700"
            >
              Yes, Close
            </button>
            <button
              onClick={() => setConfirmingClose(false)}
              className="px-2 py-0.5 text-10 font-bold uppercase bg-paper border border-ink hover:bg-surface"
            >
              Cancel
            </button>
          </div>
        ) : activeRunId ? (
          <Button
            variant="secondary"
            onClick={handleClose}
            className="!px-3 !py-1 text-11 uppercase"
            aria-label="Close active run"
          >
            Close Run ✕
          </Button>
        ) : null}
      </div>
    </div>
  );
}
