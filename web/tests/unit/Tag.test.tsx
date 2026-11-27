import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import Tag from "@/ui/Tag";

describe("Tag", () => {
  it("renders label text", () => {
    render(<Tag label="BETA" />);
    expect(screen.getByText("BETA")).toBeInTheDocument();
  });

  it("has role status", () => {
    render(<Tag label="OK" />);
    expect(screen.getByRole("status")).toBeInTheDocument();
  });
});
