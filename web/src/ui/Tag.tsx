export interface TagProps {
  label: string;
  variant?: "default" | "ember" | "outline";
  className?: string;
}

export default function Tag({ label, variant = "default", className = "" }: TagProps) {
  const base = "inline-block font-mono font-bold uppercase tracking-widest px-2 py-1 text-11";
  const variants = {
    default: "bg-ink text-paper",
    ember: "bg-ember text-ink",
    outline: "border border-ink text-ink",
  };
  return (
    <span className={[base, variants[variant], className].join(" ")} role="status">
      {label}
    </span>
  );
}
