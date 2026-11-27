import React, { useCallback, useRef, useState } from "react";
import Button from "@/ui/Button";
import Tag from "@/ui/Tag";
import SlideOver from "@/ui/SlideOver";

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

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

// ---------------------------------------------------------------------------
// Stub responses (replaced by real SSE in production)
// ---------------------------------------------------------------------------

const STUB_CITATIONS: Citation[] = [
  {
    idx: 1,
    doc: "hr_policy.pdf",
    page: 4,
    text: "Full-time employees accrue 20 days of annual leave per calendar year, prorated for partial years.",
  },
  {
    idx: 2,
    doc: "hr_policy.pdf",
    page: 7,
    text: "Sick leave is capped at 10 days per year. Medical certificates are required after 3 consecutive days.",
  },
];

const STUB_RESPONSES: Message[] = [
  {
    id: "s1",
    role: "agent",
    content:
      "Full-time employees accrue **20 days** of annual leave per calendar year, prorated for partial years. [1]",
    citations: [STUB_CITATIONS[0]],
    toolCalls: [],
    refused: false,
  },
  {
    id: "s2",
    role: "agent",
    content:
      "Sick leave is capped at **10 days per year**; a medical certificate is required after 3 consecutive days. [2]",
    citations: [STUB_CITATIONS[1]],
    toolCalls: [{ name: "current_date", args: {}, result: "2026-11-28" }],
    refused: false,
  },
  {
    id: "s3",
    role: "agent",
    content:
      "I'm sorry — that topic is outside my scope. I can only answer questions about the HR policy documents I was built on.",
    citations: [],
    toolCalls: [],
    refused: true,
  },
];

// ---------------------------------------------------------------------------
// Citation chip
// ---------------------------------------------------------------------------

function CitationChip({ idx, onClick }: { idx: number; onClick: (idx: number) => void }) {
  return (
    <button
      aria-label={`Open citation ${idx}`}
      className="inline-flex items-center justify-center w-5 h-5 text-10 font-mono font-bold border-2 border-ink bg-ember text-paper cursor-pointer hover:bg-ink hover:text-ember transition-colors"
      onClick={() => onClick(idx)}
      style={{ lineHeight: 1 }}
    >
      {idx}
    </button>
  );
}

// ---------------------------------------------------------------------------
// Tool call inspector box
// ---------------------------------------------------------------------------

function ToolCallBox({ call }: { call: ToolCall }) {
  const [open, setOpen] = useState(false);
  return (
    <div className="border-2 border-ink mt-2 font-mono text-11">
      <button
        aria-expanded={open}
        className="w-full flex items-center gap-2 px-3 py-1.5 bg-surface hover:bg-ink hover:text-paper transition-colors text-left"
        onClick={() => setOpen((v) => !v)}
      >
        <span className="font-bold uppercase text-ember">{open ? "▾" : "▸"}</span>
        <span className="font-bold">Tool:</span>
        <span className="text-ink-soft">{call.name}</span>
      </button>
      {open && (
        <div className="p-3 bg-paper border-t-2 border-ink">
          <p className="text-11 font-bold uppercase text-ink-soft mb-1">Args</p>
          <pre className="text-11 text-ink whitespace-pre-wrap">{JSON.stringify(call.args, null, 2)}</pre>
          <p className="text-11 font-bold uppercase text-ink-soft mt-2 mb-1">Result</p>
          <pre className="text-11 text-ink">{call.result}</pre>
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Message bubble
// ---------------------------------------------------------------------------

function MessageBubble({
  msg,
  onCitationClick,
}: {
  msg: Message;
  onCitationClick: (cit: Citation) => void;
}) {
  const isUser = msg.role === "user";

  const renderContent = (content: string, citations: Citation[]) => {
    const parts = content.split(/(\[\d+\])/g);
    return parts.map((part, i) => {
      const m = part.match(/^\[(\d+)\]$/);
      if (m) {
        const idx = parseInt(m[1], 10);
        const cit = citations.find((c) => c.idx === idx);
        return cit ? (
          <CitationChip key={i} idx={idx} onClick={() => onCitationClick(cit)} />
        ) : (
          <span key={i}>{part}</span>
        );
      }
      const boldParts = part.split(/(\*\*[^*]+\*\*)/g);
      return (
        <span key={i}>
          {boldParts.map((bp, j) =>
            bp.startsWith("**") && bp.endsWith("**") ? (
              <strong key={j}>{bp.slice(2, -2)}</strong>
            ) : (
              <span key={j}>{bp}</span>
            )
          )}
        </span>
      );
    });
  };

  if (msg.thinking) {
    return (
      <div className="flex gap-3 items-start">
        <div
          aria-live="polite"
          className="border-2 border-ink bg-surface px-4 py-3 max-w-prose"
        >
          <span className="font-mono text-12 text-ink-soft animate-pulse">Thinking…</span>
        </div>
      </div>
    );
  }

  return (
    <div className={`flex gap-3 items-start ${isUser ? "justify-end" : "justify-start"}`}>
      {!isUser && (
        <div
          aria-hidden="true"
          className="shrink-0 w-7 h-7 bg-ember flex items-center justify-center font-mono font-bold text-paper text-11 border-2 border-ink"
        >
          AI
        </div>
      )}
      <div className="max-w-prose flex flex-col gap-1">
        {msg.refused && (
          <Tag label="REFUSED" aria-label="Agent refused this query" className="self-start" />
        )}
        <div
          className={`border-2 border-ink px-4 py-3 text-14 leading-relaxed ${
            isUser ? "bg-ink text-paper" : "bg-paper text-ink"
          }`}
          role={msg.role === "agent" ? "article" : undefined}
          aria-label={msg.role === "agent" ? "Agent response" : undefined}
        >
          {renderContent(msg.content, msg.citations)}
        </div>
        {msg.toolCalls.map((tc, i) => (
          <ToolCallBox key={i} call={tc} />
        ))}
      </div>
      {isUser && (
        <div
          aria-hidden="true"
          className="shrink-0 w-7 h-7 bg-ink flex items-center justify-center font-mono font-bold text-paper text-11 border-2 border-ink"
        >
          U
        </div>
      )}
    </div>
  );
}

// ---------------------------------------------------------------------------
// Talk page
// ---------------------------------------------------------------------------

let _msgIdx = 0;
const uid = () => `m${++_msgIdx}`;

export default function Talk() {
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState("");
  const [activeCitation, setActiveCitation] = useState<Citation | null>(null);
  const bottomRef = useRef<HTMLDivElement>(null);
  const stubResponseIdx = useRef(0);

  const scrollToBottom = () => bottomRef.current?.scrollIntoView?.({ behavior: "smooth" });

  const handleSend = useCallback(() => {
    if (!input.trim()) return;

    const userMsg: Message = {
      id: uid(),
      role: "user",
      content: input.trim(),
      citations: [],
      toolCalls: [],
      refused: false,
    };
    const thinkingMsg: Message = {
      id: uid(),
      role: "agent",
      content: "",
      citations: [],
      toolCalls: [],
      refused: false,
      thinking: true,
    };

    setMessages((prev) => [...prev, userMsg, thinkingMsg]);
    setInput("");

    const idx = stubResponseIdx.current % STUB_RESPONSES.length;
    stubResponseIdx.current += 1;
    const response: Message = { ...STUB_RESPONSES[idx], id: uid() };

    setTimeout(() => {
      setMessages((prev) => [...prev.filter((m) => !m.thinking), response]);
      setTimeout(scrollToBottom, 50);
    }, 800);

    setTimeout(scrollToBottom, 50);
  }, [input]);

  const handleKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      handleSend();
    }
  };

  const handleReset = () => {
    setMessages([]);
    stubResponseIdx.current = 0;
    setInput("");
  };

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* Header */}
      <div className="border-b-4 border-ink bg-paper px-6 py-3 flex items-center justify-between shrink-0">
        <div>
          <h1 className="font-display font-bold text-20 uppercase tracking-tight text-ink">
            05 / Talk to It
          </h1>
          <p className="text-12 font-mono text-ink-soft mt-0.5">
            Interactive chat with the generated agent · Citations open source chunks
          </p>
        </div>
        <Button aria-label="Reset conversation" variant="secondary" onClick={handleReset}>
          Reset
        </Button>
      </div>

      {/* Message list */}
      <div
        aria-label="Conversation"
        aria-live="polite"
        className="flex-1 overflow-y-auto px-6 py-6 flex flex-col gap-6 min-h-0"
        role="log"
      >
        {messages.length === 0 && (
          <div className="flex flex-col items-center justify-center h-full gap-3 text-center">
            <div className="border-4 border-ink bg-ember w-16 h-16 flex items-center justify-center">
              <span className="font-mono font-bold text-28 text-paper">?</span>
            </div>
            <p className="font-display font-bold text-18 text-ink uppercase">Ask your agent anything</p>
            <p className="text-14 text-ink-soft max-w-xs">
              Type a question below. Citations appear as numbered chips — click to inspect the source chunk.
            </p>
          </div>
        )}
        {messages.map((msg) => (
          <MessageBubble key={msg.id} msg={msg} onCitationClick={setActiveCitation} />
        ))}
        <div ref={bottomRef} />
      </div>

      {/* Input bar */}
      <div className="border-t-4 border-ink bg-surface px-6 py-4 flex gap-3 items-end shrink-0">
        <textarea
          aria-label="Message input"
          className="flex-1 border-2 border-ink bg-paper px-3 py-2 font-mono text-14 text-ink resize-none focus:outline-none focus:border-ember"
          onChange={(e) => setInput(e.target.value)}
          onKeyDown={handleKeyDown}
          placeholder="Ask a question… (Enter to send, Shift+Enter for newline)"
          rows={2}
          value={input}
        />
        <Button aria-label="Send message" disabled={!input.trim()} onClick={handleSend}>
          Send ↵
        </Button>
      </div>

      {/* Citation slide-over */}
      <SlideOver
        open={activeCitation !== null}
        onClose={() => setActiveCitation(null)}
        title={`Source Chunk [${activeCitation?.idx ?? ""}]`}
      >
        {activeCitation && (
          <div className="flex flex-col gap-4">
            <div className="flex gap-2 items-center">
              <Tag label={activeCitation.doc} />
              <Tag label={`Page ${activeCitation.page}`} />
            </div>
            <div className="border-2 border-ink bg-paper p-4 font-mono text-13 text-ink leading-relaxed whitespace-pre-wrap">
              {activeCitation.text}
            </div>
          </div>
        )}
      </SlideOver>
    </div>
  );
}
