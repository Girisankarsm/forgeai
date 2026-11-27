import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Archive from "@/pages/Archive";

function renderArchive() {
  return render(
    <MemoryRouter>
      <Archive />
    </MemoryRouter>,
  );
}

describe("06 Archive Page", () => {
  it("renders historical run records and scores", () => {
    renderArchive();
    expect(screen.getByRole("heading", { name: /run archive/i })).toBeInTheDocument();
    expect(screen.getByText(/run_1732759200_a81f3b/i)).toBeInTheDocument();
    expect(screen.getByText(/88%/i)).toBeInTheDocument();
  });

  it("filters runs using the search box", async () => {
    const user = userEvent.setup();
    renderArchive();
    const search = screen.getByPlaceholderText(/search by run id or brief keyword/i);
    await user.type(search, "crypto");
    expect(screen.getByText(/run_1732742000_fe1980/i)).toBeInTheDocument();
    expect(screen.queryByText(/run_1732759200_a81f3b/i)).not.toBeInTheDocument();
  });

  it("enables Compare button when two runs are selected", async () => {
    const user = userEvent.setup();
    renderArchive();
    const checkboxes = screen.getAllByRole("checkbox");
    await user.click(checkboxes[0]);
    await user.click(checkboxes[1]);

    const compareBtn = screen.getByRole("button", { name: /compare selected \(2\/2\)/i });
    expect(compareBtn).toBeEnabled();

    await user.click(compareBtn);
    expect(screen.getByRole("dialog", { name: /side-by-side run comparison/i })).toBeInTheDocument();
  });
});
