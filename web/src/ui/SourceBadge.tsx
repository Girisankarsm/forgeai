import React from "react";

export interface SourceBadgeProps {
  source: "live" | "empty" | "loading";
  runId?: string;
}

export default function SourceBadge({ source, runId }: SourceBadgeProps) {
  if (source === "live") {
    return (
      <span
        className="inline-flex items-center gap-1.5 px-2.5 py-1 text-11 font-mono font-bold border border-ink bg-surface text-ink"
        title={runId ? `Loaded live from runs/${runId}` : "Loaded live from disk"}
      >
        <span className="w-2 h-2 rounded-full bg-[#10b981]" aria-hidden="true" />
        SOURCE: LIVE {runId ? `(${runId})` : ""}
      </span>
    );
  }

  if (source === "loading") {
    return (
      <span className="inline-flex items-center gap-1.5 px-2.5 py-1 text-11 font-mono font-bold border border-ink bg-surface text-ink-soft animate-pulse">
        <span className="w-2 h-2 rounded-full bg-ember" aria-hidden="true" />
        LOADING FROM DISK...
      </span>
    );
  }

  return (
    <span
      className="inline-flex items-center gap-1.5 px-2.5 py-1 text-11 font-mono font-bold border border-ink bg-paper text-ink-soft"
      title="No run data loaded"
    >
      <span className="w-2 h-2 rounded-full bg-ink-soft opacity-40" aria-hidden="true" />
      SOURCE: EMPTY
    </span>
  );
}
