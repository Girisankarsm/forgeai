export interface DiffLine {
  type: "added" | "removed" | "unchanged";
  content: string;
  lineNo?: number;
}

export interface DiffViewProps {
  lines: DiffLine[];
  label?: string;
}

const LINE_STYLES: Record<DiffLine["type"], React.CSSProperties> = {
  added: { backgroundColor: "rgba(255,79,0,0.12)", color: "var(--ink)" },
  removed: { backgroundColor: "rgba(17,17,17,0.08)", color: "var(--ink-soft)", textDecoration: "line-through" },
  unchanged: { color: "var(--ink-soft)" },
};

const LINE_MARKER: Record<DiffLine["type"], string> = {
  added: "+",
  removed: "-",
  unchanged: " ",
};

import React from "react";

export default function DiffView({ lines, label }: DiffViewProps) {
  return (
    <div
      role="region"
      aria-label={label ?? "Diff view"}
      className="border-2 border-ink overflow-x-auto font-mono text-14"
      style={{ backgroundColor: "var(--surface)" }}
    >
      {lines.map((line, i) => (
        <div
          key={i}
          style={LINE_STYLES[line.type]}
          className="flex gap-4 px-4 py-0.5 whitespace-pre"
          aria-label={`${LINE_MARKER[line.type]} ${line.content}`}
        >
          <span
            aria-hidden="true"
            className="select-none text-ink-soft w-4 shrink-0"
          >
            {LINE_MARKER[line.type]}
          </span>
          <span>{line.content}</span>
        </div>
      ))}
    </div>
  );
}
