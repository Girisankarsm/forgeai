import { useState } from "react";
import { useParams, useNavigate } from "react-router-dom";
import { useSSE } from "../hooks/useSSE";
import Button from "../ui/Button";
import HeatRail from "../ui/HeatRail";
import LogPane from "../ui/LogPane";
import Meter from "../ui/Meter";
import Tag from "../ui/Tag";

export default function Build() {
  const { runId } = useParams<{ runId: string }>();
  const navigate = useNavigate();
  const currentRunId = runId || "run_live_demo";

  const { stages, logs, meter, alert, completed, connected } = useSSE(runId || null);

  const [selectedStage, setSelectedStage] = useState<string | null>(null);
  const [showCancelConfirm, setShowCancelConfirm] = useState(false);
  const [showCheckpoint, setShowCheckpoint] = useState(false);
  const [reqApproved, setReqApproved] = useState(false);

  // Derive current stage
  const activeStage = stages.find((s) => s.status === "current") || stages[0];
  const activeStageIdx = stages.findIndex((s) => s.id === activeStage.id) + 1;

  const handleCancel = () => {
    navigate("/brief");
  };

  return (
    <div className="flex flex-col gap-8 py-4">
      {/* Top Status & Title Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-ink pb-6">
        <div className="flex flex-col gap-1">
          <div className="flex items-center gap-3">
            <Tag label={`Run: ${currentRunId}`} variant="default" />
            <span className="font-mono text-11 uppercase tracking-widest text-ink-soft">
              Status: {completed ? "Finished" : connected ? "Live SSE Connected" : "Connecting..."}
            </span>
          </div>
          <h1 className="font-display font-black text-64 text-ink leading-tight tracking-tight">
            Stage 0{activeStageIdx}: {activeStage.label}
          </h1>
        </div>

        <div className="flex items-center gap-4">
          {completed ? (
            <Button
              variant="primary"
              onClick={() => navigate(`/verdict/${currentRunId}`)}
              className="py-3 px-6"
            >
              View Verdict →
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
              <Button variant="primary" size="sm" onClick={handleCancel}>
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
        <HeatRail stages={stages} onStageClick={(id) => setSelectedStage(id)} />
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

            <Meter
              label="Token Usage"
              value={meter.tokensUsed}
              max={meter.tokensBudget}
              warnThreshold={meter.tokensBudget * 0.85}
            />

            <div className="flex justify-between font-mono text-11 uppercase tracking-widest border-t border-ink pt-3 mt-1">
              <span className="text-ink-soft">Latency</span>
              <span className="font-bold text-ink">
                {(meter.latencyMs / 1000).toFixed(1)}s
              </span>
            </div>

            <div className="flex justify-between font-mono text-11 uppercase tracking-widest border-t border-ink pt-3">
              <span className="text-ink-soft">Cost Est.</span>
              <span className="font-bold text-ink">${meter.costUsd.toFixed(3)}</span>
            </div>
          </div>

          {/* Intake Interviewer Box */}
          <div className="border-2 border-ink p-6 bg-surface flex flex-col gap-4 shadow-hard">
            <div className="flex justify-between items-center">
              <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
                Intake Clarifications
              </span>
              <Tag label="AUTO" variant="default" />
            </div>
            <p className="font-mono text-11 text-ink-soft">
              Clarifications were answered automatically using documented defaults.
            </p>
            <div className="border border-ink p-3 bg-paper font-mono text-11 flex flex-col gap-2">
              <span className="font-bold text-ink">Q1: Desired tone and audience?</span>
              <span className="text-ink-soft">
                Answered via default: Professional, for internal technical staff.
              </span>
            </div>
          </div>

          {/* Requirements Review Checkpoint */}
          <div className="border-2 border-ink p-6 bg-surface flex flex-col gap-4 shadow-hard">
            <span className="font-mono font-bold text-11 uppercase tracking-widest text-ink">
              Requirements Checkpoint
            </span>
            <p className="font-mono text-11 text-ink-soft">
              {reqApproved
                ? "✓ Requirements approved by human reviewer."
                : "Human review enabled. Review synthesized topics before agent generation."}
            </p>

            {!reqApproved && (
              <div className="flex gap-2">
                <Button
                  size="sm"
                  variant="primary"
                  onClick={() => setReqApproved(true)}
                  className="flex-1"
                >
                  Approve
                </Button>
                <Button
                  size="sm"
                  variant="secondary"
                  onClick={() => setShowCheckpoint(!showCheckpoint)}
                >
                  Inspect
                </Button>
              </div>
            )}
          </div>
        </div>
      </div>
    </div>
  );
}
