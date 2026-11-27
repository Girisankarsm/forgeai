import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Verdict from "@/pages/Verdict";

function renderVerdict() {
  return render(
    <MemoryRouter>
      <Verdict />
    </MemoryRouter>,
  );
}

describe("03 Verdict Page", () => {
  it("renders 88% hero score and progression bars", () => {
    renderVerdict();
    expect(screen.getByText("88")).toBeInTheDocument();
    expect(screen.getByText(/optimization progression/i)).toBeInTheDocument();
    expect(screen.getByText(/what still fails, and why/i)).toBeInTheDocument();
  });

  it("filters the failure ledger by search term", async () => {
    const user = userEvent.setup();
    renderVerdict();
    const searchInput = screen.getByPlaceholderText(/search question or id/i);
    await user.type(searchInput, "overseas");
    expect(screen.getByText(/case-012/i)).toBeInTheDocument();
    expect(screen.queryByText(/case-027/i)).not.toBeInTheDocument();
  });

  it("opens slide-over panel when Open Case is clicked", async () => {
    const user = userEvent.setup();
    renderVerdict();
    const openButtons = screen.getAllByRole("button", { name: /open case/i });
    await user.click(openButtons[0]);
    expect(screen.getByRole("dialog", { name: /case drilldown/i })).toBeInTheDocument();
    expect(screen.getByText(/agent's actual answer/i)).toBeInTheDocument();
  });
});
