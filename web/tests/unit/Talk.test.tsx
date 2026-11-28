import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, describe, expect, it, vi } from "vitest";
import Talk from "@/pages/Talk";

afterEach(() => {
  vi.unstubAllGlobals();
  sessionStorage.clear();
});

function renderTalk() {
  return render(
    <MemoryRouter initialEntries={["/talk/run_test_123"]}>
      <Routes>
        <Route path="/talk/:runId" element={<Talk />} />
      </Routes>
    </MemoryRouter>,
  );
}

describe("05 Talk Page", () => {
  it("renders empty state when no agent is loaded", () => {
    render(
      <MemoryRouter initialEntries={["/talk"]}>
        <Routes>
          <Route path="/talk" element={<Talk />} />
        </Routes>
      </MemoryRouter>
    );
    expect(screen.getByText(/no agent loaded/i)).toBeInTheDocument();
  });

  it("renders live chat interface when run is loaded", () => {
    renderTalk();
    expect(screen.getByText(/05 \/ talk to it/i)).toBeInTheDocument();
    expect(screen.getByRole("textbox", { name: /message input/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: /send message/i })).toBeDisabled();
  });

  it("shows a plain-language error and retries the failed prompt", async () => {
    const user = userEvent.setup();
    let postCount = 0;
    const fetchMock = vi.fn((input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input);
      if (init?.method === "POST") {
        postCount += 1;
        if (postCount === 1) {
          return Promise.resolve(new Response("internal traceback", { status: 500 }));
        }
        return Promise.resolve(new Response(
          [
            'event: token\ndata: {"token":"Saved answer."}\n\n',
            'event: done\ndata: {"answer":"Saved answer.","citations":[],"tool_calls":[],"refused":false,"session_id":"sess"}\n\n',
          ].join(""),
          { status: 200, headers: { "Content-Type": "text/event-stream" } },
        ));
      }
      if (url.endsWith("/chat")) return Promise.resolve(new Response("[]", { status: 200 }));
      if (url.includes("/chat/")) {
        return Promise.resolve(new Response(JSON.stringify({ messages: [] }), { status: 200 }));
      }
      return Promise.resolve(new Response("{}", { status: 200 }));
    });
    vi.stubGlobal("fetch", fetchMock);
    renderTalk();

    await user.type(screen.getByRole("textbox", { name: /message input/i }), "test question");
    await user.click(screen.getByRole("button", { name: /send message/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "I could not get a response right now. Please try again.",
    );
    expect(screen.queryByText(/chat error \(500\)/i)).not.toBeInTheDocument();
    expect(screen.queryByText(/internal traceback/i)).not.toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /retry message/i }));
    await waitFor(() => expect(screen.getByText("Saved answer.")).toBeInTheDocument());
    expect(postCount).toBe(2);
  });
});
