import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Brief from "@/pages/Brief";

function renderBrief() {
  return render(
    <MemoryRouter>
      <Brief />
    </MemoryRouter>,
  );
}

describe("01 Brief Page", () => {
  it("renders headline and fields A through E", () => {
    renderBrief();
    expect(
      screen.getByRole("heading", { name: /one paragraph in\. a cross-examined agent out\./i }),
    ).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: /agent brief/i })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: /builder model/i })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: /judge model/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /ignite build/i })).toBeInTheDocument();
  });

  it("disables Ignite button when brief has fewer than 10 characters", () => {
    renderBrief();
    const submitBtn = screen.getByRole("button", { name: /ignite build/i });
    expect(submitBtn).toBeDisabled();
  });

  it("enables Ignite button when brief has valid input", async () => {
    const user = userEvent.setup();
    renderBrief();
    const textarea = screen.getByRole("textbox", { name: /agent brief/i });
    await user.type(textarea, "An agent for HR policies regarding vacation leave and sick days.");
    const submitBtn = screen.getByRole("button", { name: /ignite build/i });
    expect(submitBtn).toBeEnabled();
  });

  it("shows self-preference warning when builder and judge share the same model family", async () => {
    const user = userEvent.setup();
    renderBrief();
    const judgeSelect = screen.getByRole("combobox", { name: /judge model/i });
    // Builder is llama3.1:8b by default. Switch judge to llama3.1:8b to trigger warning
    await user.selectOptions(judgeSelect, "llama3.1:8b");
    expect(screen.getByRole("alert")).toHaveTextContent(/self-preference warning/i);
  });
});
