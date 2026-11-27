export interface BarEntry {
  label: string;
  score: number;
  ciLow?: number;
  ciHigh?: number;
  isFinal?: boolean;
}

export interface ScoreBarsProps {
  entries: BarEntry[];
  maxScore?: number;
}

export default function ScoreBars({ entries, maxScore = 1 }: ScoreBarsProps) {
  const pct = (v: number) => `${Math.round((v / maxScore) * 100)}%`;

  return (
    <div role="list" aria-label="Iteration scores" className="flex flex-col gap-4">
      {entries.map((entry) => (
        <div key={entry.label} role="listitem" className="flex flex-col gap-1">
          <div className="flex justify-between font-mono text-11 uppercase tracking-widest">
            <span className="text-ink-soft">{entry.label}</span>
            <span style={{ color: entry.isFinal ? "var(--ember-text)" : "var(--ink)" }}>
              {Math.round(entry.score * 100)}%
              {entry.ciLow != null && entry.ciHigh != null && (
                <span className="text-ink-soft ml-2">
                  ({Math.round(entry.ciLow * 100)}–{Math.round(entry.ciHigh * 100)})
                </span>
              )}
            </span>
          </div>
          <div
            className="relative w-full h-6 border-2 border-ink bg-surface"
            role="progressbar"
            aria-valuenow={Math.round(entry.score * 100)}
            aria-valuemin={0}
            aria-valuemax={Math.round(maxScore * 100)}
            aria-label={`${entry.label} score`}
          >
            <div
              className="h-full"
              style={{
                width: pct(entry.score),
                backgroundColor: entry.isFinal ? "var(--ember)" : "var(--ink)",
              }}
            />
            {/* CI whiskers */}
            {entry.ciLow != null && entry.ciHigh != null && (
              <>
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-ink-soft"
                  style={{ left: pct(entry.ciLow) }}
                  aria-hidden="true"
                />
                <div
                  className="absolute top-0 bottom-0 w-0.5 bg-ink-soft"
                  style={{ left: pct(entry.ciHigh) }}
                  aria-hidden="true"
                />
              </>
            )}
          </div>
        </div>
      ))}
    </div>
  );
}
