export type StageBlockStatus = "done" | "current" | "pending" | "failed" | "skipped" | "degraded";

export interface StageBlock {
  id: string;
  label: string;
  status: StageBlockStatus;
  reason?: string;
}

export interface HeatRailProps {
  stages: StageBlock[];
  onStageClick?: (id: string) => void;
}

const STATUS_STYLES: Record<StageBlockStatus, string> = {
  done: "bg-ink text-paper border-2 border-ink",
  current: "bg-ember text-ink border-2 border-ink cursor-blink",
  pending: "bg-transparent text-ink border-2 border-ink",
  failed: "bg-ink text-paper border-2 border-ink diagonal-cross",
  skipped: "bg-transparent text-ink-soft border-2 border-dashed border-ink-soft",
  degraded: "bg-ink text-paper border-2 border-ink",
};

const STATUS_LABELS: Record<StageBlockStatus, string> = {
  done: "done",
  current: "in progress",
  pending: "pending",
  failed: "failed",
  skipped: "skipped",
  degraded: "done with warnings",
};

export default function HeatRail({ stages, onStageClick }: HeatRailProps) {
  return (
    <ul
      aria-label="Pipeline stages"
      className="flex gap-2 flex-wrap m-0 p-0"
      aria-live="polite"
      aria-atomic="false"
    >
      {stages.map((stage) => (
        <li key={stage.id} className="list-none">
          <button
            onClick={() => onStageClick?.(stage.id)}
            className={[
              "flex flex-col items-start px-3 py-2 min-w-[80px] font-mono font-bold text-11 uppercase tracking-widest transition-colors duration-fast",
              STATUS_STYLES[stage.status],
            ].join(" ")}
            aria-label={`${stage.label}: ${STATUS_LABELS[stage.status]}${stage.reason ? `. ${stage.reason}` : ""}`}
            aria-current={stage.status === "current" ? "step" : undefined}
            title={stage.reason}
          >
            <span className="flex items-center gap-1">
              {stage.status === "degraded" && (
                <span
                  aria-hidden="true"
                  className="inline-flex h-4 w-4 items-center justify-center border border-paper text-10"
                >
                  !
                </span>
              )}
              {stage.label}
            </span>
            {stage.status === "degraded" && (
              <span className="mt-1 max-w-48 text-left font-normal normal-case tracking-normal">
                {stage.reason || "Completed with warnings"}
              </span>
            )}
          </button>
        </li>
      ))}
    </ul>
  );
}
