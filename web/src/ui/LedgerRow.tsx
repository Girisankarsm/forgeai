import React from "react";

export interface LedgerRowProps {
  children: React.ReactNode;
  className?: string;
  onClick?: () => void;
  selected?: boolean;
}

export default function LedgerRow({
  children,
  className = "",
  onClick,
  selected = false,
}: LedgerRowProps) {
  const interactive = onClick != null;
  return (
    <div
      role={interactive ? "button" : undefined}
      tabIndex={interactive ? 0 : undefined}
      onClick={onClick}
      onKeyDown={
        interactive
          ? (e) => {
              if (e.key === "Enter" || e.key === " ") onClick?.();
            }
          : undefined
      }
      className={[
        "flex items-center gap-4 py-3 font-mono text-14",
        "border-b border-ink",
        selected ? "bg-ink text-paper" : "bg-transparent text-ink",
        interactive ? "cursor-pointer hover:bg-surface" : "",
        className,
      ].join(" ")}
      aria-pressed={interactive ? selected : undefined}
    >
      {children}
    </div>
  );
}
