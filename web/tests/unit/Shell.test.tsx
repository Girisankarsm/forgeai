import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { describe, expect, it } from "vitest";
import Shell from "@/Shell";

const qc = new QueryClient({ defaultOptions: { queries: { retry: false } } });

function wrap(children: React.ReactNode) {
  return (
    <QueryClientProvider client={qc}>
      <MemoryRouter>
        <Shell>{children}</Shell>
      </MemoryRouter>
    </QueryClientProvider>
  );
}

describe("Shell", () => {
  it("renders wordmark FORGE/AI", () => {
    render(wrap(<div />));
    expect(screen.getByLabelText("FORGE/AI")).toBeInTheDocument();
  });

  it("renders all 6 navigation tabs", () => {
    render(wrap(<div />));
    const links = screen.getAllByRole("link");
    const labels = links.map((l) => l.textContent ?? "");
    expect(labels.some((t) => t.includes("Brief"))).toBe(true);
    expect(labels.some((t) => t.includes("Build"))).toBe(true);
    expect(labels.some((t) => t.includes("Verdict"))).toBe(true);
    expect(labels.some((t) => t.includes("Diffs"))).toBe(true);
    expect(labels.some((t) => t.includes("Talk"))).toBe(true);
    expect(labels.some((t) => t.includes("Archive"))).toBe(true);
  });

  it("has a main landmark", () => {
    render(wrap(<div>Content</div>));
    expect(screen.getByRole("main")).toBeInTheDocument();
  });

  it("has a banner landmark", () => {
    render(wrap(<div />));
    expect(screen.getByRole("banner")).toBeInTheDocument();
  });

  it("has nav with accessible label", () => {
    render(wrap(<div />));
    expect(screen.getByRole("navigation", { name: /main navigation/i })).toBeInTheDocument();
  });
});
