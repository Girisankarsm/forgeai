import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Meter from "@/ui/Meter";

describe("Meter", () => {
  it("renders with correct aria attrs", () => {
    render(<Meter label="Tokens" value={500} max={1000} />);
    const bar = screen.getByRole("progressbar", { name: "Tokens" });
    expect(bar).toHaveAttribute("aria-valuenow", "500");
    expect(bar).toHaveAttribute("aria-valuemax", "1000");
  });

  it("shows a clear state when the token budget is reached", () => {
    render(
      <Meter
        label="Tokens Used (Prompt + Completion)"
        value={500}
        max={500}
        budgetReached
      />,
    );

    expect(screen.getByRole("status")).toHaveTextContent("BUDGET REACHED");
    expect(screen.getByText("500/500")).toBeInTheDocument();
  });
});
