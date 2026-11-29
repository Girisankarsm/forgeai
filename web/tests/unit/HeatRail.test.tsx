import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import HeatRail from "@/ui/HeatRail";
import type { StageBlock } from "@/ui/HeatRail";

const STAGES: StageBlock[] = [
  { id: "intake", label: "Intake", status: "done" },
  { id: "ground", label: "Ground", status: "current" },
  { id: "draft", label: "Draft", status: "pending" },
];

describe("HeatRail", () => {
  it("renders all stage blocks", () => {
    render(<HeatRail stages={STAGES} />);
    expect(screen.getByRole("list")).toBeInTheDocument();
    expect(screen.getAllByRole("listitem")).toHaveLength(3);
  });

  it("marks current stage with aria-current=step", () => {
    render(<HeatRail stages={STAGES} />);
    const current = screen.getByRole("button", { name: /ground: in progress/i });
    expect(current).toHaveAttribute("aria-current", "step");
  });

  it("calls onStageClick with stage id", async () => {
    const user = userEvent.setup();
    const onClick = vi.fn();
    render(<HeatRail stages={STAGES} onStageClick={onClick} />);
    await user.click(screen.getByRole("button", { name: /intake/i }));
    expect(onClick).toHaveBeenCalledWith("intake");
  });

  it("has aria-live polite for announcements", () => {
    render(<HeatRail stages={STAGES} />);
    expect(screen.getByRole("list")).toHaveAttribute("aria-live", "polite");
  });

  it("marks completed stages with warnings distinctly", () => {
    render(
      <HeatRail
        stages={[
          { id: "eval", label: "Eval Generator", status: "degraded", reason: "Only 18 valid cases." },
        ]}
      />,
    );
    const warningStage = screen.getByRole("button", {
      name: /eval generator: done with warnings/i,
    });
    expect(warningStage).toHaveClass("bg-ink", "text-paper", "border-ink");
    expect(warningStage).toHaveTextContent("!");
    expect(warningStage).toHaveTextContent("Only 18 valid cases.");
  });
});
