import { formatPercentage, formatWilsonInterval } from "./scoreFormatting";

export interface BarEntry {
  label: string;
  score: number;
  passRate?: number;
  ciLow?: number;
  ciHigh?: number;
  isFinal?: boolean;
}

export interface ScoreBarsProps {
  entries: BarEntry[];
  maxScore?: number;
}

export default function ScoreBars({ entries, maxScore = 1 }: ScoreBarsProps) {
  const pct = (v: number) => `${(v / maxScore) * 100}%`;

  return (
    <div role="list" aria-label="Iteration scores" className="flex flex-col gap-4">
      {entries.map((entry) => (
        <div key={entry.label} role="listitem" className="flex flex-col gap-1">
          <div className="flex justify-between font-mono text-11 uppercase tracking-widest">
            <span className="text-ink-soft">{entry.label}</span>
            <span style={{ color: entry.isFinal ? "var(--ember-text)" : "var(--ink)" }}>
              {formatPercentage(entry.score)}
            </span>
          </div>
          {entry.passRate != null && entry.ciLow != null && entry.ciHigh != null && (
            <p className="font-mono text-10 text-ink-soft">
              Pass rate {formatPercentage(entry.passRate)} ·{" "}
              {formatWilsonInterval(entry.ciLow, entry.ciHigh)}
            </p>
          )}
          <div
            className="relative w-full h-6 border-2 border-ink bg-surface"
            role="progressbar"
            aria-valuenow={entry.score * 100}
            aria-valuemin={0}
            aria-valuemax={Math.round(maxScore * 100)}
            aria-label={`${entry.label} pass rate`}
          >
            <div
              className="h-full"
              style={{
                width: pct(entry.score),
                backgroundColor: entry.isFinal ? "var(--ember)" : "var(--ink)",
              }}
            />
          </div>
        </div>
      ))}
    </div>
  );
}
