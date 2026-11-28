import { useCallback, useEffect, useRef, useState } from "react";
import { useParams, Link } from "react-router-dom";
import Button from "@/ui/Button";
import Tag from "@/ui/Tag";
import SlideOver from "@/ui/SlideOver";
import SourceBadge from "@/ui/SourceBadge";
import { API_BASE } from "@/api/client";
import {
  fetchJson,
  isJsonObject,
  jsonArray,
  jsonBoolean,
  jsonNumber,
  jsonString,
} from "@/api/json";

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
  error?: boolean;
  failedPrompt?: string;
}

interface ChatSessionItem {
  session_id: string;
  message_count: number;
  last_message: string;
  updated_at?: number;
}

let _msgIdx = 0;
const uid = () => `m_${Date.now()}_${++_msgIdx}`;

function parseCitation(raw: unknown, idx: number): Citation | null {
  if (!isJsonObject(raw)) return null;
  return {
    idx,
    doc: jsonString(raw.source_file, jsonString(raw.doc_name, jsonString(raw.file, "document"))),
    page: jsonNumber(raw.page, 1),
    text: jsonString(raw.text, jsonString(raw.text_preview)),
  };
}

function parseToolCall(raw: unknown): ToolCall | null {
  if (typeof raw === "string") {
    return { name: raw, args: {}, result: "executed" };
  }
  if (!isJsonObject(raw)) return null;
  return {
    name: jsonString(raw.name, "tool"),
    args: isJsonObject(raw.args) ? raw.args : {},
    result: jsonString(raw.result),
  };
}

function parseMessage(raw: unknown): Message | null {
  if (!isJsonObject(raw)) return null;
  const rawRole = jsonString(raw.role);
  if (rawRole !== "assistant" && rawRole !== "agent" && rawRole !== "user") return null;
  return {
    id: jsonString(raw.id, uid()),
    role: rawRole === "user" ? "user" : "agent",
    content: jsonString(raw.content),
    citations: jsonArray(raw.citations)
      .map((citation, index) => parseCitation(citation, index + 1))
      .filter((citation): citation is Citation => citation !== null),
    toolCalls: jsonArray(raw.tool_calls)
      .map(parseToolCall)
      .filter((tool): tool is ToolCall => tool !== null),
    refused: jsonBoolean(raw.refused),
    thinking: false,
  };
}

function parseChatSessions(value: unknown): ChatSessionItem[] {
  return jsonArray(value).flatMap((raw): ChatSessionItem[] => {
    if (!isJsonObject(raw) || typeof raw.session_id !== "string") return [];
    return [
      {
        session_id: raw.session_id,
        message_count: jsonNumber(raw.message_count),
        last_message: jsonString(raw.last_message),
        updated_at:
          typeof raw.updated_at === "number" ? raw.updated_at : undefined,
      },
    ];
  });
}

export default function Talk() {
  const { runId } = useParams<{ runId: string }>();

  // Chat session ID persisted per run in sessionStorage
  const [sessionId, setSessionId] = useState<string>(() => {
    try {
      return (runId && sessionStorage.getItem(`forge.chat.${runId}.session`)) || `sess_${Date.now()}`;
    } catch {
      return `sess_${Date.now()}`;
    }
  });

  const [sessions, setSessions] = useState<ChatSessionItem[]>([]);
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const [chatError, setChatError] = useState<string | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);

  const scrollToBottom = () => {
    bottomRef.current?.scrollIntoView?.({ behavior: "smooth" });
  };

  useEffect(() => {
    scrollToBottom();
  }, [messages]);

  // Keep sessionStorage in sync
  useEffect(() => {
    if (runId && sessionId) {
      try {
        sessionStorage.setItem(`forge.chat.${runId}.session`, sessionId);
      } catch {
        // ignore
      }
    }
  }, [runId, sessionId]);

  // Load sessions list
  const refreshSessions = useCallback(() => {
    if (!runId) return;
    fetchJson(`${API_BASE}/runs/${runId}/chat`)
      .then((data) => {
        setSessions(parseChatSessions(data));
      })
      .catch((error: unknown) => {
        console.warn("Could not load chat sessions:", error);
      });
  }, [runId]);

  // Load message history from server on mount / session change
  useEffect(() => {
    if (!runId || !sessionId) return;
    let cancelled = false;

    fetchJson(`${API_BASE}/runs/${runId}/chat/${sessionId}`)
      .then((data) => {
        if (!isJsonObject(data) || cancelled) return;
        const loaded = jsonArray(data.messages)
          .map(parseMessage)
          .filter((message): message is Message => message !== null);
        setMessages(loaded);
      })
      .catch((error: unknown) => {
        if (!cancelled) {
          console.warn("Could not load chat history:", error);
          setChatError("Chat history could not be loaded. Refresh and retry.");
        }
      });

    refreshSessions();

    return () => {
      cancelled = true;
    };
  }, [runId, sessionId, refreshSessions]);

  const handleSend = useCallback(
    async (retryText?: string, retryMessageId?: string) => {
      const userText = (retryText ?? input).trim();
      if (!userText || isStreaming || !runId) return;

      if (retryText === undefined) setInput("");

      const agentPlaceholderId = retryMessageId ?? uid();
      if (retryMessageId) {
        setMessages((prev) =>
          prev.map((message) =>
            message.id === retryMessageId
              ? { ...message, content: "", thinking: true, error: false, failedPrompt: undefined }
              : message,
          ),
        );
      } else {
        const userMsg: Message = {
          id: uid(),
          role: "user",
          content: userText,
          citations: [],
          toolCalls: [],
          refused: false,
        };
        setMessages((prev) => [
          ...prev,
          userMsg,
          {
            id: agentPlaceholderId,
            role: "agent",
            content: "",
            citations: [],
            toolCalls: [],
            refused: false,
            thinking: true,
          },
        ]);
      }
      setIsStreaming(true);
      setChatError(null);

      try {
        const response = await fetch(`${API_BASE}/runs/${runId}/chat`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: userText, session_id: sessionId }),
        });

        if (!response.ok || !response.body) {
          throw new Error("The agent could not respond.");
        }

        const reader = response.body.getReader();
        const decoder = new TextDecoder("utf-8");
        let buffer = "";
        let accumulatedText = "";
        const completion: { data?: Record<string, unknown> } = {};

        const consumeEvent = (block: string) => {
          let eventName = "message";
          const dataLines: string[] = [];
          for (const line of block.split("\n")) {
            if (line.startsWith("event:")) eventName = line.slice(6).trim();
            if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
          }
          if (dataLines.length === 0) return;
          const decoded: unknown = JSON.parse(dataLines.join("\n"));
          if (eventName === "error") throw new Error("The agent could not respond.");
          if (!isJsonObject(decoded)) return;
          if (eventName === "token" && typeof decoded.token === "string") {
            accumulatedText += decoded.token;
            setMessages((prev) =>
              prev.map((message) =>
                message.id === agentPlaceholderId
                  ? { ...message, content: accumulatedText, thinking: false }
                  : message,
              ),
            );
          }
          if (eventName === "done") completion.data = decoded;
        };

        let streamDone = false;
        while (!streamDone) {
          const chunk = await reader.read();
          if (chunk.done) {
            streamDone = true;
          } else {
            buffer += decoder.decode(chunk.value, { stream: true }).replace(/\r\n/g, "\n");
            let boundary = buffer.indexOf("\n\n");
            while (boundary >= 0) {
              consumeEvent(buffer.slice(0, boundary));
              buffer = buffer.slice(boundary + 2);
              boundary = buffer.indexOf("\n\n");
            }
          }
        }
        buffer += decoder.decode().replace(/\r\n/g, "\n");
        if (buffer.trim()) consumeEvent(buffer);
        const responseData = completion.data;
        if (!responseData) throw new Error("The agent could not complete its response.");

        const citations = jsonArray(responseData.citations)
          .map((citation, index) => parseCitation(citation, index + 1))
          .filter((citation): citation is Citation => citation !== null);
        const toolCalls = jsonArray(responseData.tool_calls)
          .map(parseToolCall)
          .filter((tool): tool is ToolCall => tool !== null);

        setMessages((prev) =>
          prev.map((message) =>
            message.id === agentPlaceholderId
              ? {
                  ...message,
                  content: jsonString(responseData.answer, accumulatedText),
                  citations,
                  toolCalls,
                  refused: jsonBoolean(responseData.refused),
                  thinking: false,
                  error: false,
                }
              : message,
          ),
        );
        refreshSessions();
      } catch {
        setMessages((prev) =>
          prev.map((message) =>
            message.id === agentPlaceholderId
              ? {
                  ...message,
                  content: "I could not get a response right now. Please try again.",
                  thinking: false,
                  error: true,
                  failedPrompt: userText,
                }
              : message,
          ),
        );
      } finally {
        setIsStreaming(false);
      }
    },
    [input, isStreaming, runId, sessionId, refreshSessions],
  );

  const handleNewConversation = () => {
    const nextSessionId = `sess_${Date.now()}`;
    setSessionId(nextSessionId);
    setMessages([]);
    setInput("");
  };

  const handleReset = async () => {
    if (!runId) return;
    const confirmed = window.confirm("Reset this conversation? All messages in this session will be deleted.");
    if (!confirmed) return;

    try {
      await fetchJson(`${API_BASE}/runs/${runId}/chat/${sessionId}`, {
        method: "DELETE",
      });
    } catch (error: unknown) {
      console.warn("Could not reset chat session:", error);
      setChatError("This conversation could not be reset. Please try again.");
      return;
    }

    handleNewConversation();
    refreshSessions();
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
      {/* Header with session controls */}
      <div className="border-b-4 border-ink bg-paper px-6 py-3 flex flex-wrap items-center justify-between gap-3 shrink-0">
        <div className="flex items-center gap-3 flex-wrap">
          <SourceBadge source="live" runId={runId} />
          <h1 className="font-display font-bold text-20 uppercase tracking-tight text-ink">
            05 / Talk to It
          </h1>
          <span className="text-12 font-mono text-ink-soft hidden md:inline">
            Live local LLM inference over verified document index
          </span>
        </div>

        {/* Session selector & actions */}
        <div className="flex items-center gap-2 flex-wrap">
          {sessions.length > 0 && (
            <select
              aria-label="Select conversation session"
              value={sessionId}
              onChange={(e) => {
                setSessionId(e.target.value);
              }}
              className="border-2 border-ink bg-surface px-2 py-1 font-mono text-11 text-ink focus:outline-none"
            >
              <option value={sessionId}>Current ({sessionId.slice(-6)})</option>
              {sessions
                .filter((s) => s.session_id !== sessionId)
                .map((s) => (
                  <option key={s.session_id} value={s.session_id}>
                    {s.session_id.slice(-6)} ({s.message_count} msgs)
                  </option>
                ))}
            </select>
          )}

          <Button
            aria-label="Start new conversation"
            variant="secondary"
            onClick={handleNewConversation}
            className="!px-2.5 !py-1 text-11 uppercase"
          >
            + New Chat
          </Button>

          <Button
            aria-label="Reset conversation"
            variant="secondary"
            onClick={() => void handleReset()}
            className="!px-2.5 !py-1 text-11 uppercase text-rose-700"
          >
            Reset
          </Button>
        </div>
      </div>

      {/* Message List */}
      {chatError && (
        <p role="status" className="px-6 pt-3 font-mono text-13 text-rose-800">
          {chatError}
        </p>
      )}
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
              Ask questions grounded strictly in the uploaded documents. Unsupported questions will be refused according to the agent&apos;s verified policy.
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
                role={msg.error ? "alert" : undefined}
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
              {msg.error && (
                <Button
                  aria-label="Retry message"
                  variant="secondary"
                  disabled={isStreaming}
                  onClick={() => void handleSend(msg.failedPrompt, msg.id)}
                  className="self-start"
                >
                  Retry
                </Button>
              )}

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
