import React from "react";
import { NavLink } from "react-router-dom";

const TABS = [
  { num: "01", label: "Brief", path: "/brief" },
  { num: "02", label: "Build", path: "/build" },
  { num: "03", label: "Verdict", path: "/verdict" },
  { num: "04", label: "Diffs", path: "/diffs" },
  { num: "05", label: "Talk to it", path: "/talk" },
  { num: "06", label: "Archive", path: "/archive" },
] as const;

interface ShellProps {
  children: React.ReactNode;
}

export default function Shell({ children }: ShellProps) {
  return (
    <div className="min-h-screen" style={{ backgroundColor: "var(--paper)" }}>
      {/* Top bar */}
      <header
        style={{ borderBottom: "var(--border-topbar)" }}
        className="sticky top-0 z-50"
        role="banner"
      >
        <div
          className="flex flex-wrap items-stretch"
          style={{ backgroundColor: "var(--paper)" }}
        >
          {/* Wordmark */}
          <div
            className="flex items-center px-6 py-4 shrink-0"
            style={{ borderRight: "var(--border-box)" }}
          >
            <span
              className="font-display font-black text-14 tracking-tight select-none"
              aria-label="FORGE/AI"
            >
              FORGE
              <span style={{ color: "var(--ember-text)" }}>/</span>
              AI
            </span>
          </div>

          {/* Navigation tabs */}
          <nav
            className="flex flex-wrap flex-1 grid-cols-2"
            aria-label="Main navigation"
          >
            {TABS.map((tab) => (
              <NavLink
                key={tab.path}
                to={tab.path}
                className={({ isActive }) =>
                  [
                    "flex items-center gap-2 px-5 py-4 font-mono text-11 font-bold uppercase tracking-widest transition-colors duration-fast no-underline",
                    "border-r last:border-r-0 min-w-0",
                    isActive
                      ? "bg-ink text-paper"
                      : "text-ink-soft hover:text-ink hover:bg-surface",
                  ].join(" ")
                }
                style={{ borderRight: "1px solid var(--ink)" }}
              >
                <span
                  style={{ color: "inherit" }}
                  className="shrink-0 opacity-50"
                >
                  {tab.num}
                </span>
                <span className="truncate">{tab.label}</span>
              </NavLink>
            ))}
          </nav>
        </div>
      </header>

      {/* Page content */}
      <main
        id="main-content"
        className="px-6 py-8"
        style={{ maxWidth: "1440px", margin: "0 auto" }}
        tabIndex={-1}
      >
        {children}
      </main>
    </div>
  );
}
