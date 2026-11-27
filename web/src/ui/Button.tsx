import React from "react";

export interface ButtonProps extends React.ButtonHTMLAttributes<HTMLButtonElement> {
  variant?: "primary" | "secondary" | "ghost";
  size?: "sm" | "md";
  children: React.ReactNode;
}

export default function Button({
  variant = "primary",
  size = "md",
  className = "",
  children,
  disabled,
  ...props
}: ButtonProps) {
  const base =
    "inline-flex items-center justify-center font-mono font-bold uppercase tracking-widest transition-colors duration-fast cursor-pointer border-2 border-ink focus-visible:outline-none";

  const sizes = {
    sm: "px-4 py-2 text-11 min-h-11",
    md: "px-6 py-3 text-11 min-h-11",
  };

  const variants = {
    primary: disabled
      ? "bg-ink-soft text-paper cursor-not-allowed shadow-none"
      : "bg-ember text-ink shadow-hard hover:translate-x-[2px] hover:translate-y-[2px] hover:shadow-none",
    secondary: "bg-surface text-ink hover:bg-ink hover:text-paper",
    ghost: "border-transparent bg-transparent text-ink hover:bg-surface",
  };

  return (
    <button
      className={[base, sizes[size], variants[variant], className].join(" ")}
      disabled={disabled}
      aria-disabled={disabled}
      {...props}
    >
      {children}
    </button>
  );
}
