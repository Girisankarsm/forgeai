/**
 * Typed API client for ForgeAI FastAPI backend.
 * Uses VITE_API_BASE environment variable or defaults to relative '/api' via Vite proxy.
 */

const configuredApiBase: unknown = import.meta.env.VITE_API_BASE;
export const API_BASE =
  typeof configuredApiBase === "string" && configuredApiBase.length > 0
    ? configuredApiBase
    : "/api";

export interface StartBuildParams {
  brief: string;
  builderModel?: string;
  judgeModel?: string;
  budgetTokens?: number;
  maxRounds?: number;
  reviewRequirements?: boolean;
  files?: File[];
}

export interface BuildResponse {
  run_id: string;
  status: string;
  message: string;
  stream_url: string;
  duplicate_files_skipped?: string[];
}

export interface BuildConfig {
  builder_model: string;
  judge_model: string;
  available_models: string[];
  budget_tokens: number;
  max_rounds: number;
}

export async function getBuildConfig(): Promise<BuildConfig> {
  const res = await fetch(`${API_BASE}/config`);
  if (!res.ok) {
    throw new Error("Build configuration is unavailable.");
  }
  const result: unknown = await res.json();
  if (
    typeof result !== "object" ||
    result === null ||
    !("builder_model" in result) ||
    typeof result.builder_model !== "string" ||
    !("judge_model" in result) ||
    typeof result.judge_model !== "string" ||
    !("available_models" in result) ||
    !Array.isArray(result.available_models) ||
    !result.available_models.every((model) => typeof model === "string") ||
    !("budget_tokens" in result) ||
    typeof result.budget_tokens !== "number" ||
    !("max_rounds" in result) ||
    typeof result.max_rounds !== "number"
  ) {
    throw new Error("The server returned invalid build configuration.");
  }
  return {
    builder_model: result.builder_model,
    judge_model: result.judge_model,
    available_models: result.available_models,
    budget_tokens: result.budget_tokens,
    max_rounds: result.max_rounds,
  };
}

export async function startBuild(params: StartBuildParams): Promise<BuildResponse> {
  const formData = new FormData();
  formData.append("brief", params.brief);
  if (params.builderModel) formData.append("builder_model", params.builderModel);
  if (params.judgeModel) formData.append("judge_model", params.judgeModel);
  if (params.budgetTokens) formData.append("budget_tokens", params.budgetTokens.toString());
  if (params.maxRounds) formData.append("max_rounds", params.maxRounds.toString());
  if (params.reviewRequirements !== undefined) {
    formData.append("review_requirements", params.reviewRequirements.toString());
  }
  if (params.files) {
    for (const f of params.files) {
      formData.append("files", f);
    }
  }

  const res = await fetch(`${API_BASE}/runs`, {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    if (res.status === 422) {
      const body: unknown = await res.json();
      if (
        typeof body === "object" &&
        body !== null &&
        "detail" in body &&
        typeof body.detail === "object" &&
        body.detail !== null &&
        "message" in body.detail &&
        typeof body.detail.message === "string"
      ) {
        throw new Error(body.detail.message);
      }
      throw new Error("The brief, token budget, or uploaded documents are invalid.");
    }
    throw new Error("The build could not be started. Please try again.");
  }

  const result: unknown = await res.json();
  if (
    typeof result !== "object" ||
    result === null ||
    !("run_id" in result) ||
    typeof result.run_id !== "string" ||
    !("status" in result) ||
    typeof result.status !== "string" ||
    !("message" in result) ||
    typeof result.message !== "string" ||
    !("stream_url" in result) ||
    typeof result.stream_url !== "string"
  ) {
    throw new Error("The server returned an invalid build response.");
  }
  return {
    run_id: result.run_id,
    status: result.status,
    message: result.message,
    stream_url: result.stream_url,
    duplicate_files_skipped:
      "duplicate_files_skipped" in result &&
      Array.isArray(result.duplicate_files_skipped) &&
      result.duplicate_files_skipped.every((name) => typeof name === "string")
        ? result.duplicate_files_skipped
        : undefined,
  };
}

export function getStreamUrl(runId: string): string {
  return `${API_BASE}/runs/${runId}/events`;
}
