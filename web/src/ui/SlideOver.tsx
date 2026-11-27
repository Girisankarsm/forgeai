import React, { useEffect, useRef } from "react";

export interface SlideOverProps {
  open: boolean;
  onClose: () => void;
  title: string;
  children: React.ReactNode;
}

export default function SlideOver({ open, onClose, title, children }: SlideOverProps) {
  const closeRef = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    if (open) closeRef.current?.focus();
  }, [open]);

  useEffect(() => {
    if (!open) return;
    const handler = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    document.addEventListener("keydown", handler);
    return () => document.removeEventListener("keydown", handler);
  }, [open, onClose]);

  if (!open) return null;

  return (
    <div role="dialog" aria-modal="true" aria-label={title} className="fixed inset-0 z-50 flex justify-end">
      {/* Backdrop */}
      <div
        className="absolute inset-0"
        style={{ backgroundColor: "rgba(17,17,17,0.5)" }}
        onClick={onClose}
        aria-hidden="true"
      />

      {/* Panel */}
      <div
        className="relative flex flex-col border-l-2 border-ink overflow-y-auto"
        style={{
          backgroundColor: "var(--surface)",
          width: "min(600px, 100vw)",
          maxHeight: "100vh",
        }}
      >
        <div className="flex items-center justify-between p-6 border-b-2 border-ink sticky top-0" style={{ backgroundColor: "var(--surface)" }}>
          <h2 className="font-mono font-bold text-14 uppercase tracking-widest">{title}</h2>
          <button
            ref={closeRef}
            onClick={onClose}
            className="font-mono font-bold text-11 uppercase px-4 py-2 border-2 border-ink hover:bg-ink hover:text-paper transition-colors duration-fast min-h-11 min-w-[44px]"
            aria-label="Close panel"
          >
            ✕
          </button>
        </div>
        <div className="p-6 flex-1">{children}</div>
      </div>
    </div>
  );
}
