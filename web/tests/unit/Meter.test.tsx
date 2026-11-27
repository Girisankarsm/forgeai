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
});
