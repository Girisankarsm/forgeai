import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Build from "@/pages/Build";

function renderBuild() {
  return render(
    <MemoryRouter>
      <Build />
    </MemoryRouter>,
  );
}

describe("02 Build Page", () => {
  it("renders pipeline progress heat rail and furnace log", () => {
    renderBuild();
    expect(screen.getByRole("list", { name: /pipeline stages/i })).toBeInTheDocument();
    expect(screen.getByRole("log", { name: /furnace log/i })).toBeInTheDocument();
    expect(screen.getByText(/resource meters/i)).toBeInTheDocument();
  });

  it("opens cancel confirmation modal when cancel button is clicked", async () => {
    const user = userEvent.setup();
    renderBuild();
    const cancelBtn = screen.getByRole("button", { name: /cancel build/i });
    await user.click(cancelBtn);
    expect(screen.getByRole("dialog", { name: /confirm build cancellation/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /confirm abort/i })).toBeInTheDocument();
  });

  it("handles requirements human approval toggle", async () => {
    const user = userEvent.setup();
    renderBuild();
    const approveBtn = screen.getByRole("button", { name: /approve/i });
    await user.click(approveBtn);
    expect(screen.getByText(/requirements approved by human reviewer/i)).toBeInTheDocument();
  });
});
