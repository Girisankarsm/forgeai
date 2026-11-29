import { useEffect, useState } from "react";
import { Link } from "react-router-dom";
import Button from "@/ui/Button";
import LedgerRow from "@/ui/LedgerRow";
import SlideOver from "@/ui/SlideOver";
import Tag from "@/ui/Tag";
import SourceBadge from "@/ui/SourceBadge";
import { API_BASE } from "@/api/client";
import { fetchJson, isJsonObject, jsonArray, jsonNumber, jsonString } from "@/api/json";

interface ArchivedRun {
  id: string;
  brief: string;
  date: string;
  builderModel: string;
  judgeModel: string;
  score: number | null;
  hasScorecard: boolean;
  status:
    | "queued"
    | "running"
    | "paused"
    | "completed"
    | "completed_with_warnings"
    | "failed"
    | "cancelled"
    | "interrupted";
  hasAgent: boolean;
}

export default function Archive() {
  const [runs, setRuns] = useState<ArchivedRun[]>([]);
  const [loading, setLoading] = useState(true);
  const [selectedForCompare, setSelectedForCompare] = useState<string[]>([]);
  const [showCompareModal, setShowCompareModal] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [showUnfinishedRuns, setShowUnfinishedRuns] = useState(false);

  const fetchRuns = () => {
    setLoading(true);
    fetchJson(`${API_BASE}/runs`)
      .then(async (data) => {
        const parsed = jsonArray(data).flatMap((run): Omit<ArchivedRun, "hasScorecard">[] => {
          if (!isJsonObject(run)) return [];
          const status = jsonString(run.status, "interrupted");
          if (
            ![
              "queued",
              "running",
              "paused",
              "completed",
              "completed_with_warnings",
              "failed",
              "cancelled",
              "interrupted",
            ].includes(status)
          ) {
            return [];
          }
          return [
            {
              id: jsonString(run.id),
              brief: jsonString(run.brief),
              date: jsonString(run.date),
              builderModel: jsonString(run.builderModel),
              judgeModel: jsonString(run.judgeModel),
              score:
                typeof run.score === "number" && Number.isFinite(run.score)
                  ? jsonNumber(run.score)
                  : null,
              status: status as ArchivedRun["status"],
              hasAgent: run.hasAgent === true,
            },
          ];
        });
        const withScorecards = await Promise.all(
          parsed.map(async (run): Promise<ArchivedRun> => {
            const response = await fetch(`${API_BASE}/runs/${run.id}/scorecard`);
            if (response.status === 404) {
              return { ...run, hasScorecard: false, score: null };
            }
            if (!response.ok) {
              throw new Error(`Could not check scorecard for ${run.id} (${response.status}).`);
            }
            return { ...run, hasScorecard: true };
          }),
        );
        setRuns(withScorecards);
      })
      .catch((error: unknown) => {
        console.warn("Could not load archived runs:", error);
        setRuns([]);
      })
      .finally(() => setLoading(false));
  };

  useEffect(() => {
    fetchRuns();
  }, []);

  const toggleCompare = (id: string) => {
    setSelectedForCompare((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : prev.length < 2 ? [...prev, id] : [prev[1], id]
    );
  };

  const matchingRuns = runs.filter((r) =>
    r.brief.toLowerCase().includes(searchQuery.toLowerCase()) ||
    r.id.toLowerCase().includes(searchQuery.toLowerCase()),
  );
  const filteredRuns = matchingRuns
    .filter((run) => showUnfinishedRuns || run.hasScorecard)
    .sort((a, b) => {
      if (a.hasScorecard !== b.hasScorecard) return a.hasScorecard ? -1 : 1;
      return b.date.localeCompare(a.date);
    });
  const unfinishedHidden = matchingRuns.filter((run) => !run.hasScorecard).length;

  return (
    <div className="flex flex-col gap-8 py-4">
      {/* Top Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-ink pb-6">
        <div>
          <div className="flex items-center gap-3">
            <h1 className="font-display font-black text-32 uppercase tracking-tight text-ink">
              Archive // Run Vault
            </h1>
            <SourceBadge source={runs.length > 0 ? "live" : "empty"} />
          </div>
          <p className="font-mono text-13 text-ink-soft mt-1">
            Historical build runs stored in local repository `runs/` directory.
          </p>
        </div>

        <div className="flex items-center gap-3">
          <Button
            variant="secondary"
            disabled={selectedForCompare.length !== 2}
            onClick={() => setShowCompareModal(true)}
          >
            Compare ({selectedForCompare.length}/2)
          </Button>
          <Button variant="primary" onClick={fetchRuns}>
            Refresh
          </Button>
        </div>
      </div>

      {/* Search Input */}
      <div className="flex items-center justify-between gap-4">
        <input
          type="text"
          placeholder="Filter by Run ID or brief description..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          aria-label="Filter archived runs"
          className="w-full max-w-md px-4 py-2 border-2 border-ink bg-surface font-mono text-13 text-ink focus:outline-none"
        />
        <div className="flex flex-col items-end gap-2">
          <label className="flex items-center gap-2 font-mono text-11 text-ink-soft">
            <input
              type="checkbox"
              checked={showUnfinishedRuns}
              onChange={(event) => setShowUnfinishedRuns(event.target.checked)}
            />
            Show unfinished runs
          </label>
          <span className="font-mono text-12 text-ink-soft">
            Showing {filteredRuns.length} of {matchingRuns.length} runs
            {!showUnfinishedRuns && unfinishedHidden > 0
              ? ` (${unfinishedHidden} unfinished hidden)`
              : ""}
          </span>
        </div>
      </div>

      {/* Runs Table */}
      <div className="border-2 border-ink bg-surface shadow-hard flex flex-col">
        {loading ? (
          <div className="py-12 text-center font-mono text-14 text-ink-soft animate-pulse">
            Scanning runs/ directory on disk...
          </div>
        ) : filteredRuns.length === 0 ? (
          <div className="py-12 text-center font-mono text-14 text-ink-soft flex flex-col items-center gap-3">
            <span>
              {matchingRuns.length > 0 && !showUnfinishedRuns
                ? "No scored runs match. Show unfinished runs to see unscored runs."
                : "Zero runs found on disk."}
            </span>
            <Link to="/">
              <Button variant="primary">Ignite First Build ↵</Button>
            </Link>
          </div>
        ) : (
          filteredRuns.map((run) => (
            <LedgerRow key={run.id} className="p-4 justify-between flex-wrap gap-4 border-b border-ink">
              <div className="flex items-center gap-4">
                <input
                  type="checkbox"
                  checked={selectedForCompare.includes(run.id)}
                  onChange={() => toggleCompare(run.id)}
                  aria-label={`Select ${run.id} for comparison`}
                  className="w-4 h-4 border-2 border-ink cursor-pointer accent-ember"
                />
                <div className="flex flex-col">
                  <span className="font-bold font-mono text-14 text-ink">{run.id}</span>
                  <span className="text-12 font-mono text-ink-soft line-clamp-1">{run.brief}</span>
                </div>
              </div>

              <div className="flex items-center gap-3">
                <Tag
                  label={
                    run.hasScorecard && run.score !== null
                      ? `${(run.score * 100).toFixed(1)}%`
                      : "Not scored"
                  }
                  variant={
                    run.hasScorecard && run.score !== null && run.score >= 0.7
                      ? "default"
                      : "outline"
                  }
                />
                <Tag label={run.status.toUpperCase()} />
                <span className="font-mono text-12 text-ink-soft">{run.date}</span>
                <Link to={`/verdict/${run.id}`}>
                  <Button size="sm" variant="secondary">Verdict</Button>
                </Link>
                {run.hasAgent && (
                  <Link to={`/talk/${run.id}`}>
                    <Button size="sm" variant="primary">Chat</Button>
                  </Link>
                )}
              </div>
            </LedgerRow>
          ))
        )}
      </div>

      {/* Compare Modal */}
      <SlideOver
        open={showCompareModal}
        onClose={() => setShowCompareModal(false)}
        title="Compare Scorecards"
      >
        <div className="flex flex-col gap-4 font-mono text-13">
          <p className="text-ink-soft">Comparing Run {selectedForCompare[0]} vs {selectedForCompare[1]}</p>
          <div className="grid grid-cols-2 gap-4 border-2 border-ink p-4 bg-paper">
            <div>
              <span className="font-bold text-ink">{selectedForCompare[0]}</span>
            </div>
            <div>
              <span className="font-bold text-ink">{selectedForCompare[1]}</span>
            </div>
          </div>
        </div>
      </SlideOver>
    </div>
  );
}
