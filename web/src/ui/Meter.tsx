export interface MeterProps {
  label: string;
  value: number;
  max: number;
  unit?: string;
  warnThreshold?: number;
}

export default function Meter({ label, value, max, unit = "", warnThreshold }: MeterProps) {
  const pct = max > 0 ? Math.min(1, value / max) : 0;
  const isWarning = warnThreshold != null && value >= warnThreshold;
  const displayVal = value.toLocaleString();
  const displayMax = max.toLocaleString();

  return (
    <div className="font-mono text-11 uppercase tracking-widest" aria-label={`${label}: ${displayVal} of ${displayMax}${unit}`}>
      <div className="flex justify-between mb-1">
        <span className="text-ink-soft">{label}</span>
        <span style={{ color: isWarning ? "var(--ember-text)" : "var(--ink)" }}>
          {displayVal}/{displayMax}
          {unit}
        </span>
      </div>
      <div
        className="w-full h-2 border border-ink bg-surface"
        role="progressbar"
        aria-valuenow={value}
        aria-valuemin={0}
        aria-valuemax={max}
        aria-label={label}
      >
        <div
          className="h-full"
          style={{
            width: `${pct * 100}%`,
            backgroundColor: isWarning ? "var(--ember)" : "var(--ink)",
          }}
        />
      </div>
    </div>
  );
}
