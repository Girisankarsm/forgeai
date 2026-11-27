import React from "react";

export interface BoxProps {
  children: React.ReactNode;
  className?: string;
  as?: React.ElementType;
  bordered?: boolean;
}

export default function Box({
  children,
  className = "",
  as: Tag = "div",
  bordered = true,
}: BoxProps) {
  return (
    <Tag
      className={["p-4", bordered ? "border-2 border-ink" : "", "bg-surface", className].join(
        " ",
      )}
    >
      {children}
    </Tag>
  );
}
