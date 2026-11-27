import { useEffect, useRef, useState } from "react";

export interface LogLine {
  id: string;
  level: "info" | "warn" | "error" | "debug";
  text: string;
  ts?: number;
}

export interface LogPaneProps {
  lines: LogLine[];
  maxHeight?: string;
}

const LEVEL_COLOR: Record<LogLine["level"], string> = {
  info: "var(--paper)",
  warn: "var(--ember)",
  error: "var(--ember-text)",
  debug: "var(--ink-soft)",
};

export default function LogPane({ lines, maxHeight = "320px" }: LogPaneProps) {
  const bottomRef = useRef<HTMLDivElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const [paused, setPaused] = useState(false);

  useEffect(() => {
    if (!paused && typeof bottomRef.current?.scrollIntoView === "function") {
      bottomRef.current.scrollIntoView({ behavior: "smooth" });
    }
  }, [lines, paused]);

  const handleScroll = () => {
    const el = containerRef.current;
    if (!el) return;
    const atBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 10;
    setPaused(!atBottom);
  };

  return (
    <div
      ref={containerRef}
      onScroll={handleScroll}
      role="log"
      aria-live="polite"
      aria-label="Furnace log"
      className="overflow-y-auto font-mono text-14 p-4 border-2 border-ink"
      style={{
        backgroundColor: "var(--ink)",
        color: "var(--paper)",
        maxHeight,
        position: "relative",
      }}
    >
      {lines.map((line) => (
        <div key={line.id} className="whitespace-pre-wrap break-all">
          <span style={{ color: LEVEL_COLOR[line.level] }}>{line.text}</span>
        </div>
      ))}
      {paused && (
        <div
          className="sticky bottom-2 left-0 right-0 text-center font-mono text-11 uppercase tracking-widest py-1"
          style={{ backgroundColor: "var(--ink-soft)", color: "var(--paper)" }}
        >
          Scroll paused — scroll to bottom to resume
        </div>
      )}
      <div ref={bottomRef} />
    </div>
  );
}
