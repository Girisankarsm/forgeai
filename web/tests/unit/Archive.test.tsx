import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it } from "vitest";
import Archive from "@/pages/Archive";

describe("06 Archive Page", () => {
  it("renders archive vault header", () => {
    render(
      <MemoryRouter>
        <Archive />
      </MemoryRouter>
    );
    expect(screen.getByText(/archive \/\/ run vault/i)).toBeInTheDocument();
  });

  it("shows search filter input", () => {
    render(
      <MemoryRouter>
        <Archive />
      </MemoryRouter>
    );
    expect(screen.getByPlaceholderText(/filter by run id or brief/i)).toBeInTheDocument();
  });
});
