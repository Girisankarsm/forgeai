import React from "react";

export interface FieldProps {
  label: string;
  letter?: string;
  error?: string;
  hint?: string;
  required?: boolean;
  children: React.ReactElement<React.HTMLAttributes<HTMLElement>>;
  htmlFor?: string;
}

export default function Field({
  label,
  letter,
  error,
  hint,
  required,
  children,
  htmlFor,
}: FieldProps) {
  const id = htmlFor ?? `field-${label.toLowerCase().replace(/\s+/g, "-")}`;
  const hintId = hint ? `${id}-hint` : undefined;
  const errorId = error ? `${id}-error` : undefined;

  const childWithId = React.cloneElement(children, {
    id,
    "aria-required": required,
    "aria-invalid": !!error,
    "aria-describedby": [hintId, errorId].filter(Boolean).join(" ") || undefined,
  });

  return (
    <div className="flex flex-col gap-2">
      <label htmlFor={id} className="font-mono font-bold text-11 uppercase tracking-widest flex gap-2 items-center">
        {letter && (
          <span
            className="inline-flex items-center justify-center w-5 h-5 text-11 font-bold border border-ink"
            aria-hidden="true"
          >
            {letter}
          </span>
        )}
        {label}
        {required && <span aria-hidden="true" style={{ color: "var(--ember-text)" }}>*</span>}
      </label>
      {hint && (
        <p id={hintId} className="font-mono text-11 text-ink-soft">
          {hint}
        </p>
      )}
      {childWithId}
      {error && (
        <p id={errorId} role="alert" className="font-mono text-11" style={{ color: "var(--ember-text)" }}>
          {error}
        </p>
      )}
    </div>
  );
}
