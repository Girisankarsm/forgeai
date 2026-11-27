import React, { useCallback, useEffect, useRef, useState } from "react";
import { useParams, Link } from "react-router-dom";
import Button from "@/ui/Button";
import Tag from "@/ui/Tag";
import SlideOver from "@/ui/SlideOver";
import SourceBadge from "@/ui/SourceBadge";

interface Citation {
  idx: number;
  doc: string;
  page: number;
  text: string;
}

interface ToolCall {
  name: string;
  args: Record<string, unknown>;
  result: string;
}

interface Message {
  id: string;
  role: "user" | "agent";
  content: string;
  citations: Citation[];
  toolCalls: ToolCall[];
  refused: boolean;
  thinking?: boolean;
}

let _msgIdx = 0;
const uid = () => `m_${Date.now()}_${++_msgIdx}`;

export default function Talk() {
  const { runId } = useParams<{ runId: string }>();
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const sessionId = useRef(`sess_${Date.now()}`);

  const scrollToBottom = () => {
    bottomRef.current?.scrollIntoView?.({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  const handleSend = useCallback(async () => {
    if (!input.trim() || isStreaming || !runId) return;

    const userText = input.trim();
    setInput("");

    const userMsg: Message = {
      id: uid(),
      role: "user",
      content: userText,
      citations: [],
      toolCalls: [],
      refused: false,
    };

    const agentPlaceholderId = uid();
    const agentMsg: Message = {
      id: agentPlaceholderId,
      role: "agent",
      content: "",
      citations: [],
      toolCalls: [],
      refused: false,
      thinking: true,
    };

    setMessages((prev) => [...prev, userMsg, agentMsg]);
    setIsStreaming(true);

    try {
      const response = await fetch(`http://localhost:8000/api/runs/${runId}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: userText,
          session_id: sessionId.current,
        }),
      });

      if (!response.ok) {
        throw new Error(`Chat error (${response.status}): ${await response.text()}`);
      }

      const reader = response.body?.getReader();
      const decoder = new TextDecoder("utf-8");
      let accumulatedText = "";
      let finalData: any = null;

      if (reader) {
        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          const chunk = decoder.decode(value, { stream: true });
          const lines = chunk.split("\n");

          for (const line of lines) {
            if (line.startsWith("event: token")) {
              // next line is data
            } else if (line.startsWith("data: ")) {
              try {
                const parsed = JSON.parse(line.slice(6));
                if (parsed.token) {
                  accumulatedText += parsed.token;
                  setMessages((prev) =>
                    prev.map((m) =>
                      m.id === agentPlaceholderId
                        ? { ...m, content: accumulatedText, thinking: false }
                        : m
                    )
                  );
                } else if (parsed.answer) {
                  finalData = parsed;
                }
              } catch {
                // partial JSON chunk
              }
            }
          }
        }
      }

      if (finalData) {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === agentPlaceholderId
              ? {
                  ...m,
                  content: finalData.answer,
                  citations: (finalData.citations || []).map((c: any, i: number) => ({
                    idx: i + 1,
                    doc: c.source_file || c.doc_name || "document",
                    page: c.page || 1,
                    text: c.text || c.text_preview || "",
                  })),
                  toolCalls: (finalData.tool_calls || []).map((t: any) => ({
                    name: t.name || "tool",
                    args: t.args || {},
                    result: String(t.result || ""),
                  })),
                  refused: finalData.refused || false,
                  thinking: false,
                }
              : m
          )
        );
      }
    } catch (err: any) {
      setMessages((prev) =>
        prev.map((m) =>
          m.id === agentPlaceholderId
            ? {
                ...m,
                content: `Error: ${err.message || "Failed to reach agent"}`,
                thinking: false,
              }
            : m
        )
      );
    } finally {
      setIsStreaming(false);
    }
  }, [input, isStreaming, runId]);

  const handleReset = async () => {
    if (runId) {
      try {
        await fetch(`http://localhost:8000/api/runs/${runId}/chat/${sessionId.current}`, {
          method: "DELETE",
        });
      } catch {}
    }
    sessionId.current = `sess_${Date.now()}`;
    setMessages([]);
    setInput("");
  };

  if (!runId) {
    return (
      <div className="flex flex-col items-center justify-center py-20 gap-4 text-center">
        <SourceBadge source="empty" />
        <h2 className="font-display font-bold text-24 uppercase text-ink">No Agent Loaded</h2>
        <p className="text-14 font-mono text-ink-soft max-w-md">
          Please select a completed run from the Archive to talk with its compiled agent.
        </p>
        <Link to="/archive">
          <Button variant="primary">Choose Agent from Archive ↵</Button>
        </Link>
      </div>
    );
  }

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* Header */}
      <div className="border-b-4 border-ink bg-paper px-6 py-3 flex items-center justify-between shrink-0">
        <div className="flex items-center gap-3">
          <SourceBadge source="live" runId={runId} />
          <h1 className="font-display font-bold text-20 uppercase tracking-tight text-ink">
            05 / Talk to It
          </h1>
          <span className="text-12 font-mono text-ink-soft hidden md:inline">
            Live local LLM inference over verified document index
          </span>
        </div>
        <Button aria-label="Reset conversation" variant="secondary" onClick={handleReset}>
          Reset
        </Button>
      </div>

      {/* Message List */}
      <div
        aria-label="Conversation"
        aria-live="polite"
        className="flex-1 overflow-y-auto px-6 py-6 flex flex-col gap-6 min-h-0 max-w-4xl mx-auto w-full"
        role="log"
      >
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full gap-4 text-center py-12">
            <div className="border-4 border-ink bg-ember w-16 h-16 flex items-center justify-center shadow-hard">
              <span className="font-mono font-bold text-28 text-paper">AI</span>
            </div>
            <h2 className="font-display font-bold text-20 text-ink uppercase">
              Agent Loaded for Run {runId}
            </h2>
            <p className="text-14 font-mono text-ink-soft max-w-md">
              Ask questions grounded strictly in the uploaded documents. Unsupported questions will be refused according to the agent's verified policy.
            </p>
          </div>
        )}

        {messages.map((msg) => (
          <div
            key={msg.id}
            className={`flex gap-3 items-start ${msg.role === "user" ? "justify-end" : "justify-start"}`}
          >
            {msg.role === "agent" && (
              <div className="shrink-0 w-8 h-8 bg-ember flex items-center justify-center font-mono font-bold text-paper text-12 border-2 border-ink">
                AI
              </div>
            )}
            <div className="max-w-2xl flex flex-col gap-2">
              {msg.refused && (
                <Tag label="REFUSED" aria-label="Agent refused this query" className="self-start" />
              )}
              <div
                className={`border-2 border-ink px-5 py-3.5 text-14 leading-relaxed font-mono ${
                  msg.role === "user" ? "bg-ink text-paper" : "bg-paper text-ink"
                }`}
              >
                {msg.thinking ? (
                  <span className="text-ink-soft animate-pulse">Consulting document index & model...</span>
                ) : (
                  <div className="whitespace-pre-wrap">{msg.content}</div>
                )}
              </div>

              {/* Citations */}
              {msg.citations.length > 0 && (
                <div className="flex flex-wrap gap-2 pt-1 items-center">
                  <span className="font-mono text-11 text-ink-soft uppercase font-bold">Citations:</span>
                  {msg.citations.map((c) => (
                    <button
                      key={c.idx}
                      onClick={() => setActiveCitation(c)}
                      className="inline-flex items-center gap-1.5 px-2 py-0.5 border border-ink bg-surface hover:bg-ember hover:text-paper font-mono text-11 transition-colors"
                      title={c.doc}
                    >
                      <span className="font-bold text-ember">[{c.idx}]</span>
                      <span className="max-w-[140px] truncate">{c.doc}</span>
                    </button>
                  ))}
                </div>
              )}

              {/* Tool Calls */}
              {msg.toolCalls.map((t, idx) => (
                <div key={idx} className="border-2 border-ink p-3 bg-surface font-mono text-12">
                  <div className="font-bold text-ember uppercase">Tool Invoked: {t.name}</div>
                  <pre className="text-11 text-ink-soft mt-1">{JSON.stringify(t.args, null, 2)}</pre>
                  <div className="text-11 mt-1 font-bold">Result: {t.result}</div>
                </div>
              ))}
            </div>

            {msg.role === "user" && (
              <div className="shrink-0 w-8 h-8 bg-ink flex items-center justify-center font-mono font-bold text-paper text-12 border-2 border-ink">
                U
              </div>
            )}
          </div>
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input Bar */}
      <div className="border-t-4 border-ink bg-surface px-6 py-4 flex gap-3 items-end shrink-0 max-w-4xl mx-auto w-full">
        <textarea
          aria-label="Message input"
          rows={2}
          value={input}
          disabled={isStreaming}
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === "Enter" && !e.shiftKey) {
              e.preventDefault();
              void handleSend();
            }
          }}
          placeholder="Ask a question grounded in the run's documents (Enter to send)..."
          className="flex-1 border-2 border-ink bg-paper px-3 py-2 font-mono text-14 text-ink resize-none focus:outline-none"
        />
        <Button aria-label="Send message" disabled={!input.trim() || isStreaming} onClick={() => void handleSend()}>
          Send ↵
        </Button>
      </div>

      {/* Citation Slide-over */}
      <SlideOver
        open={activeCitation !== null}
        onClose={() => setActiveCitation(null)}
        title={activeCitation ? `Citation [${activeCitation.idx}]: ${activeCitation.doc}` : "Citation Detail"}
      >
        {activeCitation && (
          <div className="flex flex-col gap-4 font-mono text-13">
            <div className="flex gap-2">
              <Tag label={activeCitation.doc} />
              <Tag label={`Page ${activeCitation.page}`} />
            </div>
            <div className="p-4 bg-paper border-2 border-ink whitespace-pre-wrap leading-relaxed text-ink">
              {activeCitation.text}
            </div>
          </div>
        )}
      </SlideOver>
    </div>
  );
}
