import { useEffect } from "react";

export interface ToastProps {
  message: string;
  level?: "info" | "error" | "warn";
  onDismiss: () => void;
  durationMs?: number;
}

const LEVEL_STYLES = {
  info: { backgroundColor: "var(--ink)", color: "var(--paper)" },
  error: { backgroundColor: "var(--ember-text)", color: "var(--paper)" },
  warn: { backgroundColor: "var(--ember)", color: "var(--ink)" },
};

export default function Toast({
  message,
  level = "info",
  onDismiss,
  durationMs = 4000,
}: ToastProps) {
  useEffect(() => {
    const t = setTimeout(onDismiss, durationMs);
    return () => clearTimeout(t);
  }, [onDismiss, durationMs]);

  return (
    <div
      role="alert"
      aria-live="assertive"
      className="fixed bottom-6 right-6 z-50 flex items-center gap-4 px-6 py-4 border-2 border-ink font-mono text-14 shadow-hard"
      style={LEVEL_STYLES[level]}
    >
      <span>{message}</span>
      <button
        onClick={onDismiss}
        className="font-bold text-11 uppercase tracking-widest hover:opacity-70 min-h-11 min-w-[44px]"
        aria-label="Dismiss notification"
      >
        ✕
      </button>
    </div>
  );
}
