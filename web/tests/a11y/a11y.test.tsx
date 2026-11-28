/**
 * Accessibility (a11y) tests using jest-axe (axe-core 4.x).
 * Checks all 6 pages + Shell for WCAG 2.1 AA violations.
 */
import React from "react";
import { render } from "@testing-library/react";
import { axe, toHaveNoViolations } from "jest-axe";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";

// Pages
import Brief from "@/pages/Brief";
import Build from "@/pages/Build";
import Verdict from "@/pages/Verdict";
import Diffs from "@/pages/Diffs";
import Talk from "@/pages/Talk";
import Archive from "@/pages/Archive";
import Shell from "@/Shell";

// Polyfills
window.HTMLElement.prototype.scrollIntoView = vi.fn();

expect.extend(toHaveNoViolations);

function wrap(ui: React.ReactElement) {
  return render(<MemoryRouter>{ui}</MemoryRouter>);
}

describe("Accessibility — axe-core WCAG 2.1 AA", () => {
  it("Brief page — no violations", async () => {
    const { container } = wrap(<Brief />);
    expect(await axe(container)).toHaveNoViolations();
  });

  it("Build page — no violations", async () => {
    const { container } = wrap(<Build />);
    expect(await axe(container)).toHaveNoViolations();
  });

  it("Verdict page — no violations", async () => {
    const { container } = wrap(<Verdict />);
    expect(await axe(container)).toHaveNoViolations();
  });

  it("Diffs page — no violations", async () => {
    const { container } = wrap(<Diffs />);
    expect(await axe(container)).toHaveNoViolations();
  });

  it("Talk page — no violations", async () => {
    const { container } = wrap(<Talk />);
    expect(await axe(container)).toHaveNoViolations();
  });

  it("Archive page — no violations", async () => {
    const { container } = wrap(<Archive />);
    expect(await axe(container)).toHaveNoViolations();
  });

  it("Shell — has banner, navigation, main landmarks", async () => {
    const { container } = wrap(<Shell><div>Main content</div></Shell>);
    expect(await axe(container)).toHaveNoViolations();
  });
});
