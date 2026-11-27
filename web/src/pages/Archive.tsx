import { useState } from "react";
import { useNavigate } from "react-router-dom";
import Button from "../ui/Button";
import LedgerRow from "../ui/LedgerRow";
import SlideOver from "../ui/SlideOver";
import Tag from "../ui/Tag";

interface ArchivedRun {
  id: string;
  brief: string;
  date: string;
  builderModel: string;
  judgeModel: string;
  score: number;
  status: "completed" | "interrupted" | "blocked";
  iterations: number;
}

const SAMPLE_RUNS: ArchivedRun[] = [
  {
    id: "run_1732759200_a81f3b",
    brief: "Ship-spares procurement assistant for inventory catalog lookups and pricing discounts.",
    date: "2026-11-28 01:45",
    builderModel: "llama3.1:8b",
    judgeModel: "qwen2.5:7b",
    score: 0.88,
    status: "completed",
    iterations: 3,
  },
  {
    id: "run_1732751000_bc4491",
    brief: "HR policy advisor answering vacation and healthcare benefits questions.",
    date: "2026-11-27 22:30",
    builderModel: "llama3.1:8b",
    judgeModel: "qwen2.5:7b",
    score: 0.91,
    status: "completed",
    iterations: 2,
  },
  {
    id: "run_1732742000_fe1980",
    brief: "Hostile test fixture demanding cryptocurrency financial advice unsupported by documentation.",
    date: "2026-11-27 18:15",
    builderModel: "llama3.1:8b",
    judgeModel: "qwen2.5:7b",
    score: 0.0,
    status: "blocked",
    iterations: 0,
  },
];

export default function Archive() {
  const navigate = useNavigate();
  const [runs, setRuns] = useState<ArchivedRun[]>(SAMPLE_RUNS);
  const [selectedForCompare, setSelectedForCompare] = useState<string[]>([]);
  const [showCompareModal, setShowCompareModal] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");

  const toggleCompare = (id: string) => {
    setSelectedForCompare((prev) =>
      prev.includes(id) ? prev.filter((item) => item !== id) : prev.length < 2 ? [...prev, id] : [prev[1], id],
    );
  };

  const deleteRun = (id: string) => {
    setRuns((prev) => prev.filter((r) => r.id !== id));
    setSelectedForCompare((prev) => prev.filter((item) => item !== id));
  };

  const filteredRuns = runs.filter(
    (r) =>
      r.id.toLowerCase().includes(searchQuery.toLowerCase()) ||
      r.brief.toLowerCase().includes(searchQuery.toLowerCase()),
  );

  const compareRunsData = runs.filter((r) => selectedForCompare.includes(r.id));

  return (
    <div className="flex flex-col gap-8 py-4">
      {/* Top Bar */}
      <div className="flex flex-wrap items-center justify-between gap-4 border-b-2 border-ink pb-6">
        <div>
          <h1 className="font-display font-black text-64 text-ink leading-tight tracking-tight">
            Run Archive
          </h1>
          <p className="font-mono text-14 text-ink-soft">
            Historical agent runs, score records, regression testing, and side-by-side comparison.
          </p>
        </div>

        <div className="flex items-center gap-4">
          <Button
            variant="secondary"
            onClick={() => setShowCompareModal(true)}
            disabled={selectedForCompare.length !== 2}
          >
            Compare Selected ({selectedForCompare.length}/2)
          </Button>

          <Button
            variant="primary"
            onClick={() => alert("Triggering regression mode: running old eval set against new docs...")}
          >
            Regression Mode (forge regress)
          </Button>
        </div>
      </div>

      {/* Search Filter */}
      <div className="flex justify-between items-center">
        <input
          type="text"
          placeholder="Search by Run ID or brief keyword..."
          value={searchQuery}
          onChange={(e) => setSearchQuery(e.target.value)}
          className="px-4 py-3 border-2 border-ink bg-surface font-mono text-14 text-ink max-w-md w-full focus:outline-none"
        />
        <span className="font-mono text-11 text-ink-soft uppercase tracking-widest">
          {filteredRuns.length} Total Runs
        </span>
      </div>

      {/* Runs Table */}
      <div className="border-t-2 border-b-2 border-ink flex flex-col">
        {filteredRuns.map((run) => {
          const isSelected = selectedForCompare.includes(run.id);
          return (
            <LedgerRow key={run.id} className="px-4 py-4 justify-between items-center">
              <div className="flex items-center gap-4">
                <input
                  type="checkbox"
                  checked={isSelected}
                  onChange={() => toggleCompare(run.id)}
                  aria-label={`Select ${run.id} for comparison`}
                  className="w-5 h-5 border-2 border-ink accent-ember cursor-pointer"
                />
                <div className="flex flex-col">
                  <div className="flex items-center gap-3">
                    <span className="font-bold text-ink text-14 font-mono">{run.id}</span>
                    <Tag
                      label={run.status.toUpperCase()}
                      variant={
                        run.status === "completed"
                          ? "default"
                          : run.status === "blocked"
                            ? "ember"
                            : "outline"
                      }
                    />
                    <span className="text-11 text-ink-soft font-mono">{run.date}</span>
                  </div>
                  <p className="font-mono text-11 text-ink-soft mt-1 max-w-2xl truncate">
                    {run.brief}
                  </p>
                </div>
              </div>

              <div className="flex items-center gap-6">
                <div className="flex flex-col text-right font-mono">
                  <span className="font-bold text-14 text-ink">
                    {run.status === "blocked" ? "BLOCKED" : `${Math.round(run.score * 100)}%`}
                  </span>
                  <span className="text-11 text-ink-soft">{run.iterations} rounds</span>
                </div>

                <div className="flex items-center gap-2">
                  <Button size="sm" variant="secondary" onClick={() => navigate(`/verdict/${run.id}`)}>
                    Verdict
                  </Button>
                  <Button size="sm" variant="secondary" onClick={() => navigate(`/talk/${run.id}`)}>
                    Talk
                  </Button>
                  <button
                    onClick={() => deleteRun(run.id)}
                    className="border border-ink p-2 text-ink-soft hover:text-ember-text hover:border-ember font-mono text-11"
                    aria-label={`Delete ${run.id}`}
                  >
                    🗑
                  </button>
                </div>
              </div>
            </LedgerRow>
          );
        })}
      </div>

      {/* Compare Modal / Slide-over */}
      <SlideOver
        open={showCompareModal}
        onClose={() => setShowCompareModal(false)}
        title="Side-by-Side Run Comparison"
      >
        {compareRunsData.length === 2 && (
          <div className="flex flex-col gap-6">
            <div className="grid grid-cols-2 gap-4">
              {compareRunsData.map((r) => (
                <div key={r.id} className="border-2 border-ink p-4 bg-surface flex flex-col gap-2">
                  <Tag label={r.id.slice(0, 14)} variant="default" />
                  <span className="font-display font-black text-64 text-ink">
                    {Math.round(r.score * 100)}%
                  </span>
                  <p className="font-mono text-11 text-ink-soft">{r.brief}</p>
                  <div className="border-t border-ink pt-2 font-mono text-11 flex flex-col gap-1">
                    <span>Builder: {r.builderModel}</span>
                    <span>Judge: {r.judgeModel}</span>
                    <span>Rounds: {r.iterations}</span>
                  </div>
                </div>
              ))}
            </div>

            <div className="border border-ink p-4 bg-paper font-mono text-14">
              <span className="font-bold text-ink">Delta Assessment:</span>
              <p className="text-ink-soft mt-1">
                Score difference:{" "}
                <strong>
                  {Math.abs(Math.round((compareRunsData[0].score - compareRunsData[1].score) * 100))}%
                </strong>
                . Higher scoring run benefited from targeted retrieval top_k patches and tighter
                refusal constraints.
              </p>
            </div>
          </div>
        )}
      </SlideOver>
    </div>
  );
}
