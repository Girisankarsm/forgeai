import React, { useEffect } from "react";
import { NavLink, useLocation, useNavigate } from "react-router-dom";
import { useActiveRun } from "./context/RunContext";
import RunBar from "./ui/RunBar";

interface ShellProps {
  children: React.ReactNode;
}

export default function Shell({ children }: ShellProps) {
  const { activeRunId, setActiveRunId } = useActiveRun();
  const location = useLocation();
  const navigate = useNavigate();

  // Extract page and runId from pathname e.g. /build/run_123 -> ["build", "run_123"]
  const parts = location.pathname.split("/").filter(Boolean);
  const currentTab = parts[0] || "brief";
  const urlRunId = parts[1];

  // 1. Sync URL runId into active run context if present
  useEffect(() => {
    if (urlRunId && urlRunId !== activeRunId) {
      setActiveRunId(urlRunId);
    }
  }, [urlRunId, activeRunId, setActiveRunId]);

  // 2. Redirect /build -> /build/:activeRunId if activeRunId exists and URL has none
  useEffect(() => {
    const runTabs = ["build", "verdict", "diffs", "talk"];
    if (runTabs.includes(currentTab) && !urlRunId && activeRunId) {
      navigate(`/${currentTab}/${activeRunId}`, { replace: true });
    }
  }, [currentTab, urlRunId, activeRunId, navigate]);

  const tabs = [
    { num: "01", label: "Brief", path: "/brief", exact: true },
    {
      num: "02",
      label: "Build",
      path: activeRunId ? `/build/${activeRunId}` : "/build",
      base: "/build",
    },
    {
      num: "03",
      label: "Verdict",
      path: activeRunId ? `/verdict/${activeRunId}` : "/verdict",
      base: "/verdict",
    },
    {
      num: "04",
      label: "Diffs",
      path: activeRunId ? `/diffs/${activeRunId}` : "/diffs",
      base: "/diffs",
    },
    {
      num: "05",
      label: "Talk to it",
      path: activeRunId ? `/talk/${activeRunId}` : "/talk",
      base: "/talk",
    },
    { num: "06", label: "Archive", path: "/archive", exact: true },
  ];

  return (
    <div className="min-h-screen" style={{ backgroundColor: "var(--paper)" }}>
      {/* Top bar */}
      <header
        style={{ borderBottom: "var(--border-topbar)" }}
        className="sticky top-0 z-50 bg-paper"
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
            {tabs.map((tab) => {
              const isTabActive = tab.base
                ? location.pathname.startsWith(tab.base)
                : location.pathname === tab.path;

              return (
                <NavLink
                  key={tab.label}
                  to={tab.path}
                  className={[
                    "flex items-center gap-2 px-5 py-4 font-mono text-11 font-bold uppercase tracking-widest transition-colors duration-fast no-underline",
                    "border-r last:border-r-0 min-w-0",
                    isTabActive
                      ? "bg-ink text-paper"
                      : "text-ink-soft hover:text-ink hover:bg-surface",
                  ].join(" ")}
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
              );
            })}
          </nav>
        </div>

        {/* Persistent Run Bar */}
        <RunBar />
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
