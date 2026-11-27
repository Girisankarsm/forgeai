import { act, fireEvent, render, screen, waitFor } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import Talk from "@/pages/Talk";

// scrollIntoView polyfill
window.HTMLElement.prototype.scrollIntoView = vi.fn();

function renderTalk() {
  return render(
    <MemoryRouter>
      <Talk />
    </MemoryRouter>,
  );
}

describe("05 Talk Page", () => {
  it("renders the page heading", () => {
    renderTalk();
    expect(screen.getByText(/05 \/ talk to it/i)).toBeInTheDocument();
  });

  it("shows empty state before any message", () => {
    renderTalk();
    expect(screen.getByText(/ask your agent anything/i)).toBeInTheDocument();
  });

  it("renders Send button disabled when input is empty", () => {
    renderTalk();
    const btn = screen.getByRole("button", { name: /send message/i });
    expect(btn).toBeDisabled();
  });

  it("enables Send button when user types", async () => {
    renderTalk();
    const textarea = screen.getByRole("textbox", { name: /message input/i });
    fireEvent.change(textarea, { target: { value: "What is the leave policy?" } });
    const btn = screen.getByRole("button", { name: /send message/i });
    expect(btn).not.toBeDisabled();
  });

  it("sends a message on Send button click and shows user bubble", async () => {
    renderTalk();
    const textarea = screen.getByRole("textbox", { name: /message input/i });
    fireEvent.change(textarea, { target: { value: "What is the leave policy?" } });
    const btn = screen.getByRole("button", { name: /send message/i });
    fireEvent.click(btn);
    expect(screen.getByText(/what is the leave policy\?/i)).toBeInTheDocument();
  });

  it("clears input after sending", () => {
    renderTalk();
    const textarea = screen.getByRole("textbox", { name: /message input/i }) as HTMLTextAreaElement;
    fireEvent.change(textarea, { target: { value: "Hello" } });
    fireEvent.click(screen.getByRole("button", { name: /send message/i }));
    expect(textarea.value).toBe("");
  });

  it("renders Reset button", () => {
    renderTalk();
    expect(screen.getByRole("button", { name: /reset conversation/i })).toBeInTheDocument();
  });

  it("shows thinking state while waiting for agent response", async () => {
    renderTalk();
    const textarea = screen.getByRole("textbox", { name: /message input/i });
    fireEvent.change(textarea, { target: { value: "Annual leave?" } });
    fireEvent.click(screen.getByRole("button", { name: /send message/i }));
    // thinking bubble should appear immediately
    expect(screen.getByText(/thinking…/i)).toBeInTheDocument();
  });

  it("has accessible log role on conversation area", () => {
    renderTalk();
    expect(screen.getByRole("log")).toBeInTheDocument();
  });
});
