import { act, render, screen } from "@testing-library/react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { useSSE } from "@/hooks/useSSE";

class FakeEventSource {
  static latest: FakeEventSource;
  onmessage: ((event: MessageEvent) => void) | null = null;
  onopen: (() => void) | null = null;
  onerror: (() => void) | null = null;
  listeners = new Map<string, EventListener[]>();

  constructor(_url: string) {
    FakeEventSource.latest = this;
  }

  addEventListener(type: string, listener: EventListener): void {
    const listeners = this.listeners.get(type) ?? [];
    listeners.push(listener);
    this.listeners.set(type, listeners);
  }

  close(): void {}

  dispatch(type: string, data: string): void {
    const event = new MessageEvent(type, { data });
    for (const listener of this.listeners.get(type) ?? []) {
      listener(event);
    }
  }

  dispatchMessage(data: string): void {
    this.onmessage?.(new MessageEvent("message", { data }));
  }
}

function SSEProbe() {
  const { stages, logs } = useSSE("run_sse_test");
  return (
    <>
      <div data-testid="stages">{JSON.stringify(stages)}</div>
      <div role="log">{logs.map((line) => line.text).join("\n")}</div>
    </>
  );
}

describe("useSSE", () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it("ignores null stage payloads and records unnamed SSE messages", () => {
    vi.stubGlobal("EventSource", FakeEventSource);
    render(<SSEProbe />);

    expect(() => {
      act(() => FakeEventSource.latest.dispatch("stage_started", "null"));
      act(() => FakeEventSource.latest.dispatch("stage_done", '{"stage":null}'));
    }).not.toThrow();

    act(() => FakeEventSource.latest.dispatchMessage('{"msg":"untyped event"}'));

    expect(screen.getByTestId("stages")).toHaveTextContent('"label":"Intake","status":"pending"');
    expect(screen.getByRole("log")).toHaveTextContent("untyped event");
  });
});
