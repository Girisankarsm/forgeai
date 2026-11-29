import React, { useEffect, useRef, useState, useId } from "react";
import { useNavigate } from "react-router-dom";
import { API_BASE, getBuildConfig, startBuild } from "../api/client";
import { STORAGE_KEY_PENDING_INTAKE } from "../context/RunContext";
import Button from "../ui/Button";
import Dropzone, { DroppedFile } from "../ui/Dropzone";
import Field from "../ui/Field";
import Tag from "../ui/Tag";

function getModelFamily(model: string): string {
  const m = model.toLowerCase();
  if (m.includes("llama")) return "llama";
  if (m.includes("qwen")) return "qwen";
  if (m.includes("mistral")) return "mistral";
  if (m.includes("deepseek")) return "deepseek";
  if (m.includes("phi")) return "phi";
  return model;
}

function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

function getFileKey(file: File): string {
  return `${file.name}\u0000${file.size}\u0000${file.lastModified}`;
}

function hasDuplicateSuffix(name: string): boolean {
  return /\s\(\d+\)(?=\.[^.]+$|$)/i.test(name);
}

interface IntakeQuestion {
  id: string;
  question: string;
  why: string;
  default: string;
}


function readFileBytes(file: File): Promise<Uint8Array> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onerror = () => reject(reader.error ?? new Error("File content could not be read."));
    reader.onabort = () => reject(new Error("File content reading was interrupted."));
    reader.onload = () => {
      if (reader.result instanceof ArrayBuffer) {
        resolve(new Uint8Array(reader.result));
      } else {
        reject(new Error("File content was not returned as bytes."));
      }
    };
    reader.readAsArrayBuffer(file);
  });
}

function bytesEqual(left: Uint8Array, right: Uint8Array): boolean {
  return left.length === right.length && left.every((byte, index) => byte === right[index]);
}

export default function Brief() {
  const navigate = useNavigate();
  const runIdSeed = useId().replace(/[:]/g, "").slice(0, 6);

  const [briefText, setBriefText] = useState("");
  const [files, setFiles] = useState<File[]>([]);
  const filesRef = useRef<File[]>([]);
  const fileContentsRef = useRef(new Map<string, { name: string; bytes: Uint8Array }>());
  const [fileWarnings, setFileWarnings] = useState<string[]>([]);
  const [availableModels, setAvailableModels] = useState<string[]>([]);
  const [builderModel, setBuilderModel] = useState("");
  const [judgeModel, setJudgeModel] = useState("");
  const [budgetTokens, setBudgetTokens] = useState<number | null>(null);
  const [maxRounds, setMaxRounds] = useState<number | null>(null);
  const [configError, setConfigError] = useState<string | null>(null);
  const [reviewReqs, setReviewReqs] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [submitError, setSubmitError] = useState<string | null>(null);
  const [intakeRunId, setIntakeRunId] = useState<string | null>(null);
  const [intakeQuestions, setIntakeQuestions] = useState<IntakeQuestion[]>([]);
  const [intakeAnswers, setIntakeAnswers] = useState<Record<string, string>>({});
  const [useDefaultsAvailable, setUseDefaultsAvailable] = useState(false);

  useEffect(() => {
    let active = true;
    getBuildConfig()
      .then((config) => {
        if (!active) return;
        const models = Array.from(
          new Set([...config.available_models, config.builder_model, config.judge_model]),
        );
        setAvailableModels(models);
        setBuilderModel(config.builder_model);
        setJudgeModel(config.judge_model);
        setBudgetTokens(config.budget_tokens);
        setMaxRounds(config.max_rounds);
      })
      .catch(() => {
        if (active) setConfigError("Model choices are unavailable; server defaults will be used.");
      });
    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const pendingRunId = window.sessionStorage.getItem(STORAGE_KEY_PENDING_INTAKE);
    if (!pendingRunId) return;
    const controller = new AbortController();
    fetch(`${API_BASE}/runs/${encodeURIComponent(pendingRunId)}/intake`, {
      signal: controller.signal,
    })
      .then(async (response) => {
        if (!response.ok) throw new Error("No unanswered intake interview was found.");
        const result: unknown = await response.json();
        if (
          typeof result !== "object" ||
          result === null ||
          !("questions" in result) ||
          !Array.isArray(result.questions)
        ) {
          throw new Error("The server returned invalid intake questions.");
        }
        const questions = result.questions.filter(
          (question): question is IntakeQuestion =>
            typeof question === "object" &&
            question !== null &&
            "id" in question &&
            typeof question.id === "string" &&
            "question" in question &&
            typeof question.question === "string" &&
            "default" in question &&
            typeof question.default === "string",
        );
        setIntakeRunId(pendingRunId);
        setIntakeQuestions(questions.slice(0, 5));
        setIntakeAnswers(
          Object.fromEntries(questions.map((question) => [question.id, question.default])),
        );
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          window.sessionStorage.removeItem(STORAGE_KEY_PENDING_INTAKE);
        }
      });
    return () => controller.abort();
  }, []);

  // Validation
  const briefValid = briefText.trim().length >= 10;
  const sameFamilyWarning =
    Boolean(builderModel && judgeModel) &&
    getModelFamily(builderModel) === getModelFamily(judgeModel);

  const handleFilesDropped = async (droppedList: DroppedFile[]) => {
    const newFiles: File[] = [];
    const warnings: string[] = [];
    const seenNames = new Set(filesRef.current.map((file) => file.name.toLowerCase()));

    for (const d of droppedList) {
      const f = d.file;
      const lower = f.name.toLowerCase();

      if (f.size === 0) {
        warnings.push(`${f.name}: File is 0 bytes`);
        continue;
      }
      if (f.size > 50 * 1024 * 1024) {
        warnings.push(`${f.name}: File exceeds 50MB limit`);
        continue;
      }
      if (seenNames.has(lower)) {
        warnings.push(`${f.name}: Duplicate file already added`);
        continue;
      }
      if (hasDuplicateSuffix(f.name)) {
        warnings.push(`${f.name}: Duplicate-looking filename skipped`);
        continue;
      }

      let bytes: Uint8Array | undefined;
      try {
        bytes = await readFileBytes(f);
      } catch (error) {
        const detail = error instanceof Error ? error.message : "unknown file-read error";
        warnings.push(`${f.name}: Could not check duplicate content (${detail}); file was added`);
      }
      if (
        filesRef.current.some((file) => file.name.toLowerCase() === lower) ||
        seenNames.has(lower)
      ) {
        warnings.push(`${f.name}: Duplicate file already added`);
        continue;
      }
      const matchingContent = bytes
        ? Array.from(fileContentsRef.current.values()).find((entry) => bytesEqual(entry.bytes, bytes))
        : undefined;
      if (matchingContent) {
        warnings.push(`${f.name}: Duplicate content matches ${matchingContent.name}; file skipped`);
        continue;
      }

      seenNames.add(lower);
      newFiles.push(f);
      if (bytes) {
        fileContentsRef.current.set(getFileKey(f), { name: f.name, bytes });
      }
    }

    if (newFiles.length > 0) {
      filesRef.current = [...filesRef.current, ...newFiles];
      setFiles(filesRef.current);
    }
    setFileWarnings(warnings);
  };

  const removeFile = (index: number) => {
    const removed = filesRef.current[index];
    filesRef.current = filesRef.current.filter((_, currentIndex) => currentIndex !== index);
    if (removed) fileContentsRef.current.delete(getFileKey(removed));
    setFiles(filesRef.current);
  };

  const handleSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if ((!briefValid && !intakeRunId) || submitting) return;

    setSubmitting(true);
    setSubmitError(null);
    setUseDefaultsAvailable(false);

    try {
      if (intakeRunId) {
        await submitIntakeAnswers(false);
        return;
      }

      const formData = new FormData();
      formData.append("brief", briefText);
      if (builderModel) formData.append("builder_model", builderModel);
      if (judgeModel) formData.append("judge_model", judgeModel);
      if (budgetTokens) formData.append("budget_tokens", budgetTokens.toString());
      if (maxRounds) formData.append("max_rounds", maxRounds.toString());
      formData.append("review_requirements", reviewReqs.toString());
      files.forEach((file) => formData.append("files", file));

      const controller = new AbortController();
      const timeout = window.setTimeout(() => controller.abort(), 120_000);
      let response: Response;
      try {
        response = await fetch(`${API_BASE}/intake/questions`, {
          method: "POST",
          body: formData,
          signal: controller.signal,
        });
      } finally {
        window.clearTimeout(timeout);
      }
      if (!response.ok) {
        throw new Error("Could not prepare intake questions. You can use defaults to continue.");
      }
      const result: unknown = await response.json();
      if (
        typeof result !== "object" ||
        result === null ||
        !("run_id" in result) ||
        typeof result.run_id !== "string" ||
        !("questions" in result) ||
        !Array.isArray(result.questions)
      ) {
        throw new Error("The server returned an invalid intake response.");
      }
      const questions = result.questions.filter(
        (question): question is IntakeQuestion =>
          typeof question === "object" &&
          question !== null &&
          "id" in question &&
          typeof question.id === "string" &&
          "question" in question &&
          typeof question.question === "string" &&
          "default" in question &&
          typeof question.default === "string",
      ).slice(0, 5);
      const runId = result.run_id;
      window.sessionStorage.setItem(STORAGE_KEY_PENDING_INTAKE, runId);
      setIntakeRunId(runId);
      setIntakeQuestions(questions);
      setIntakeAnswers(
        Object.fromEntries(questions.map((question) => [question.id, question.default])),
      );

      if (questions.length === 0) {
        await submitIntakeAnswers(true, runId);
      } else {
        setSubmitting(false);
      }
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Failed to prepare intake");
      setUseDefaultsAvailable(true);
      setSubmitting(false);
    }
  };

  const submitIntakeAnswers = async (skipped: boolean, runId = intakeRunId) => {
    if (!runId) throw new Error("No intake run is waiting for answers.");
    setSubmitting(true);
    const controller = new AbortController();
    const timeout = window.setTimeout(() => controller.abort(), 120_000);
    let response: Response;
    try {
      response = await fetch(`${API_BASE}/intake/answers`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          run_id: runId,
          answers: skipped
            ? Object.fromEntries(intakeQuestions.map((question) => [question.id, question.default]))
            : intakeAnswers,
          skipped,
        }),
        signal: controller.signal,
      });
    } finally {
      window.clearTimeout(timeout);
    }
    if (!response.ok) {
      throw new Error("Could not submit intake answers. Use defaults to continue.");
    }
    const result: unknown = await response.json();
    if (typeof result !== "object" || result === null || !("run_id" in result)) {
      throw new Error("The server returned an invalid run response.");
    }
    window.sessionStorage.removeItem(STORAGE_KEY_PENDING_INTAKE);
    navigate(`/build/${runId}`);
  };

  const handleUseDefaults = async () => {
    setSubmitting(true);
    setSubmitError(null);
    try {
      if (intakeRunId) {
        await submitIntakeAnswers(true);
        return;
      }
      const res = await startBuild({
        brief: briefText,
        builderModel: builderModel || undefined,
        judgeModel: judgeModel || undefined,
        budgetTokens: budgetTokens ?? undefined,
        maxRounds: maxRounds ?? undefined,
        reviewRequirements: reviewReqs,
        files,
      });
      navigate(`/build/${res.run_id}`);
    } catch (err) {
      setSubmitError(err instanceof Error ? err.message : "Could not continue with defaults.");
      setSubmitting(false);
    }
  };

  return (
    <div className="grid grid-cols-1 lg:grid-cols-12 gap-12 items-start py-4">
      {/* Left Column */}
      <div className="lg:col-span-5 flex flex-col gap-6">
        <div>
          <Tag label={`Agent Foundry · Run ${runIdSeed}`} variant="ember" />
        </div>
        <h1 className="font-display font-black text-64 text-ink leading-tight tracking-tighter">
          One paragraph in. A cross-examined agent out.
        </h1>
        <p className="font-mono text-14 text-ink-soft leading-relaxed">
          Autonomously synthesizes requirements, profiles documentation, determines chunking
          parameters, generates evaluation suites, tests retrieval, and refines prompts with
          critic-optimizer iterations.
        </p>

        <div className="border-2 border-ink p-5 bg-surface flex flex-col gap-2">
          <span className="font-mono font-bold text-13 uppercase tracking-wider text-ink">
            Guaranteed Reliability
          </span>
          <p className="font-mono text-13 text-ink-soft leading-normal">
            Deterministic groundability guards prevent hallucinating answers for unsupported topics.
            Tool choices are validated against required evidence before agent generation.
          </p>
        </div>
      </div>

      {/* Right Column: Form */}
      <form
        onSubmit={(e) => {
          void handleSubmit(e);
        }}
        className="lg:col-span-7 flex flex-col gap-8 border-2 border-ink p-8 bg-surface shadow-hard"
      >
        {/* Field A: Brief */}
        <Field
          letter="A"
          label="Agent Brief"
          required
          hint="Describe the agent's target role, duties, and core tasks in one clear paragraph."
          error={
            briefText.length > 0 && !briefValid
              ? "Brief must be at least 10 characters long"
              : undefined
          }
        >
          <textarea
            rows={4}
            value={briefText}
            onChange={(e) => setBriefText(e.target.value)}
            placeholder="e.g., An assistant for ship-spares procurement that looks up parts in the catalog, computes quantities and pricing totals, and refuses unsupported inquiry..."
            className="w-full p-4 border-2 border-ink font-mono text-14 bg-paper text-ink focus:outline-none"
          />
        </Field>

        {/* Field B: Documents */}
        <div className="flex flex-col gap-3">
          <div className="font-mono font-bold text-11 uppercase tracking-widest flex gap-2 items-center">
            <span className="inline-flex items-center justify-center w-5 h-5 text-11 font-bold border border-ink">
              B
            </span>
            Source Documents
          </div>
          <p className="font-mono text-11 text-ink-soft">
            Upload policies, catalogues, tables, or documentation (PDF, CSV, DOCX, TXT, MD).
          </p>

          <Dropzone
            onFiles={(droppedList) => {
              void handleFilesDropped(droppedList);
            }}
            accept={[".pdf", ".csv", ".docx", ".txt", ".md"]}
          />

          {/* Warnings */}
          {fileWarnings.length > 0 && (
            <div
              role="status"
              aria-live="polite"
              className="border border-ink p-3 bg-paper font-mono text-11 text-ember-text flex flex-col gap-1"
            >
              {fileWarnings.map((warning, idx) => (
                <div key={idx}>Warning: {warning}</div>
              ))}
            </div>
          )}

          <p role="status" aria-live="polite" className="font-mono text-11 text-ink">
            {files.length} document{files.length === 1 ? "" : "s"} selected:{" "}
            {files.length > 0 ? files.map((file) => file.name).join(", ") : "none"}
          </p>

          {/* File chips */}
          {files.length > 0 && (
            <div className="flex flex-col gap-2 mt-2" role="list" aria-label="Attached documents">
              {files.map((f, idx) => (
                <div
                  key={`${f.name}-${idx}`}
                  role="listitem"
                  className="flex items-center justify-between p-3 border-2 border-ink bg-paper font-mono text-11"
                >
                  <div className="flex items-center gap-3 truncate">
                    <span className="font-bold text-ink uppercase">{f.name.split(".").pop()}</span>
                    <span className="truncate text-ink">{f.name}</span>
                    <span className="text-ink-soft shrink-0">({formatBytes(f.size)})</span>
                  </div>
                  <button
                    type="button"
                    onClick={() => removeFile(idx)}
                    className="border border-ink px-2 py-1 text-ink font-bold hover:bg-ink hover:text-paper min-h-[32px] min-w-[32px]"
                    aria-label={`Remove ${f.name}`}
                  >
                    ✕
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>

        {/* Field C: Builder Model */}
        <Field
          letter="C"
          label="Builder Model"
          hint="Model family used to draft and optimize the agent."
        >
          <select
            value={builderModel}
            onChange={(e) => setBuilderModel(e.target.value)}
            disabled={availableModels.length === 0}
            className="w-full p-3 border-2 border-ink font-mono text-14 bg-paper text-ink"
          >
            {availableModels.length === 0 && <option value="">Using server default</option>}
            {availableModels.map((model) => (
              <option key={model} value={model}>
                {model}
              </option>
            ))}
          </select>
        </Field>

        {/* Field D: Judge Model */}
        <div className="flex flex-col gap-2">
          <Field
            letter="D"
            label="Judge Model"
            hint="Independent model family for scoring and calibration."
          >
            <select
              value={judgeModel}
              onChange={(e) => setJudgeModel(e.target.value)}
              disabled={availableModels.length === 0}
              className="w-full p-3 border-2 border-ink font-mono text-14 bg-paper text-ink"
            >
              {availableModels.length === 0 && <option value="">Using server default</option>}
              {availableModels.map((model) => (
                <option key={model} value={model}>
                  {model}
                </option>
              ))}
            </select>
          </Field>

          {configError && (
            <p role="status" className="font-mono text-11 text-ink-soft">
              {configError}
            </p>
          )}

          {sameFamilyWarning && (
            <div
              role="alert"
              className="border-2 border-ink p-3 bg-paper font-mono text-11"
              style={{ color: "var(--ember-text)" }}
            >
              ⚠ Self-preference warning: Builder and Judge share the same model family (
              {getModelFamily(builderModel)}). Using different families defends against bias.
            </div>
          )}
        </div>

        {/* Field E: Budget & Rounds */}
        <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
          <Field
            letter="E"
            label={`Token Budget: ${budgetTokens?.toLocaleString() ?? "Loading…"}`}
            hint="Maximum tokens allocated across all rounds."
          >
            <input
              type="range"
              min={10000}
              max={200000}
              step={5000}
              value={budgetTokens ?? 0}
              disabled={budgetTokens === null}
              onChange={(e) => setBudgetTokens(Number(e.target.value))}
              className="w-full accent-ember cursor-pointer"
            />
          </Field>

          <Field
            label={`Max Rounds: ${maxRounds ?? "Loading…"}`}
            hint="Maximum optimizer-critic iterations."
          >
            <input
              type="range"
              min={1}
              max={3}
              step={1}
              value={maxRounds ?? 0}
              disabled={maxRounds === null}
              onChange={(e) => setMaxRounds(Number(e.target.value))}
              className="w-full accent-ember cursor-pointer"
            />
          </Field>
        </div>

        {/* Checkbox: Human Checkpoint */}
        <div className="flex items-center gap-3 pt-2">
          <input
            id="review-reqs-cb"
            type="checkbox"
            checked={reviewReqs}
            onChange={(e) => setReviewReqs(e.target.checked)}
            className="w-5 h-5 border-2 border-ink rounded-none accent-ember cursor-pointer"
          />
          <label
            htmlFor="review-reqs-cb"
            className="font-mono text-11 uppercase font-bold tracking-widest cursor-pointer"
          >
            Review requirements before building (Human Checkpoint)
          </label>
        </div>

        {intakeQuestions.length > 0 && (
          <section
            aria-label="Intake questions"
            className="border-2 border-ink p-5 bg-paper flex flex-col gap-5"
          >
            <h2 className="font-mono font-bold text-13 uppercase tracking-widest">
              Intake questions
            </h2>
            {intakeQuestions.map((question, index) => (
              <Field
                key={question.id}
                letter={String(index + 1)}
                label={question.question}
                hint={`${question.why}${question.why ? " " : ""}Default: ${question.default || "(none)"}`}
              >
                <input
                  type="text"
                  value={intakeAnswers[question.id] ?? question.default}
                  onChange={(event) =>
                    setIntakeAnswers((current) => ({
                      ...current,
                      [question.id]: event.target.value,
                    }))
                  }
                  className="w-full p-3 border-2 border-ink font-mono text-14 bg-surface text-ink"
                />
              </Field>
            ))}
            <Button
              type="button"
              variant="secondary"
              disabled={submitting}
              onClick={() => {
                void handleUseDefaults();
              }}
            >
              Skip, use defaults
            </Button>
          </section>
        )}

        {/* Errors */}
        {submitError && (
          <div
            role="alert"
            className="border-2 border-ink p-4 bg-paper font-mono text-11 text-ember-text"
          >
            {submitError}
          </div>
        )}
        {submitError && useDefaultsAvailable && (
          <Button
            type="button"
            variant="secondary"
            disabled={submitting}
            onClick={() => {
              void handleUseDefaults();
            }}
          >
            Use defaults
          </Button>
        )}

        {/* Submit */}
        <div className="flex flex-col gap-2 pt-4">
          <Button
            type="submit"
            disabled={(!briefValid && !intakeRunId) || submitting}
            variant="primary"
            className="w-full text-14 py-4"
          >
            {submitting
              ? "Preparing intake..."
              : intakeRunId
                ? "Continue with answers →"
                : "Ignite build →"}
          </Button>

          {!briefValid && (
            <span className="font-mono text-11 text-ink-soft text-center">
              Enter at least 10 characters in the agent brief to ignite the build.
            </span>
          )}
        </div>
      </form>
    </div>
  );
}
