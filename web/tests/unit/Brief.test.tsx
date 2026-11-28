import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import Brief from "@/pages/Brief";

vi.mock("@/api/client", () => ({
  getBuildConfig: vi.fn().mockResolvedValue({
    builder_model: "alpha:1",
    judge_model: "beta:1",
    available_models: ["alpha:1", "beta:1"],
    budget_tokens: 200000,
    max_rounds: 3,
  }),
  startBuild: vi.fn(),
}));

async function renderBrief() {
  const view = render(
    <MemoryRouter>
      <Brief />
    </MemoryRouter>,
  );
  await screen.findAllByRole("option", { name: "alpha:1" });
  return view;
}

describe("01 Brief Page", () => {
  it("renders headline and fields A through E", async () => {
    await renderBrief();
    expect(
      screen.getByRole("heading", { name: /one paragraph in\. a cross-examined agent out\./i }),
    ).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: /agent brief/i })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: /builder model/i })).toBeInTheDocument();
    expect(screen.getByRole("combobox", { name: /judge model/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /ignite build/i })).toBeInTheDocument();
  });

  it("disables Ignite button when brief has fewer than 10 characters", async () => {
    await renderBrief();
    const submitBtn = screen.getByRole("button", { name: /ignite build/i });
    expect(submitBtn).toBeDisabled();
  });

  it("enables Ignite button when brief has valid input", async () => {
    const user = userEvent.setup();
    await renderBrief();
    const textarea = screen.getByRole("textbox", { name: /agent brief/i });
    await user.type(textarea, "An agent for HR policies regarding vacation leave and sick days.");
    const submitBtn = screen.getByRole("button", { name: /ignite build/i });
    expect(submitBtn).toBeEnabled();
  });

  it("shows self-preference warning when builder and judge share the same model family", async () => {
    const user = userEvent.setup();
    await renderBrief();
    const judgeSelect = screen.getByRole("combobox", { name: /judge model/i });
    await screen.findAllByRole("option", { name: "alpha:1" });
    await user.selectOptions(judgeSelect, "alpha:1");
    expect(await screen.findByRole("alert")).toHaveTextContent(/self-preference warning/i);
  });
});
