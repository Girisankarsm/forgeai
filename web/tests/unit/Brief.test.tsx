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

  it("warns about likely unrelated documents without blocking the build", async () => {
    const user = userEvent.setup();
    await renderBrief();
    await user.type(
      screen.getByRole("textbox", { name: /agent brief/i }),
      "An HR assistant that answers employee questions about leave and benefits.",
    );
    await user.upload(
      screen.getByLabelText("File input"),
      new File(["supplier terms"], "supplier_terms.md", { type: "text/markdown" }),
    );

    expect(await screen.findByText(/Possible document mismatch/i)).toHaveTextContent(
      "supplier_terms.md",
    );
    expect(screen.getByText(/1 document selected: supplier_terms\.md/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /ignite build/i })).toBeEnabled();
  });

  it("skips files with duplicate content and reports the retained file count", async () => {
    const user = userEvent.setup();
    await renderBrief();
    await user.upload(screen.getByLabelText("File input"), [
      new File(["same policy content"], "leave_policy.md", { type: "text/markdown" }),
      new File(["same policy content"], "copy_of_policy.md", { type: "text/markdown" }),
    ]);

    expect(
      await screen.findByText(/Duplicate content matches leave_policy\.md; file skipped/i),
    ).toBeInTheDocument();
    expect(screen.getByText(/1 document selected: leave_policy\.md/)).toBeInTheDocument();
  });

  it("skips duplicate-numbered filenames and clearly reports an empty selection", async () => {
    const user = userEvent.setup();
    await renderBrief();
    await user.upload(
      screen.getByLabelText("File input"),
      new File(["policy content"], "leave_policy (1).md", { type: "text/markdown" }),
    );

    expect(await screen.findByText(/Duplicate-looking filename skipped/i)).toBeInTheDocument();
    expect(screen.getByText("0 documents selected: none")).toBeInTheDocument();
  });
});
