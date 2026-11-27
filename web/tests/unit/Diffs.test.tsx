import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Diffs from "@/pages/Diffs";

function renderDiffs() {
  return render(
    <MemoryRouter>
      <Diffs />
    </MemoryRouter>,
  );
}

describe("04 Diffs Page", () => {
  it("renders optimizer change log with patch operations and tags", () => {
    renderDiffs();
    expect(screen.getByText(/change log history/i)).toBeInTheDocument();
    expect(screen.getAllByText(/set_top_k/i)[0]).toBeInTheDocument();
    expect(screen.getByText(/tighten_refusal_prompt/i)).toBeInTheDocument();
  });

  it("switches active diff and displays before/after definition view", async () => {
    const user = userEvent.setup();
    renderDiffs();
    const secondRow = screen.getByText(/tighten_refusal_prompt/i);
    await user.click(secondRow);
    expect(screen.getByText(/explicitly refuse questions on crypto/i)).toBeInTheDocument();
  });
});
