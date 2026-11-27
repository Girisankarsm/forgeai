/**
 * Typed API client for ForgeAI FastAPI backend.
 */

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

  const res = await fetch("/api/builds", {
    method: "POST",
    body: formData,
  });

  if (!res.ok) {
    const errorText = await res.text();
    throw new Error(`Failed to start build: ${res.status} ${errorText}`);
  }

  return (await res.json()) as BuildResponse;
}

export async function getRunDetails(runId: string): Promise<Record<string, unknown>> {
  const res = await fetch(`/api/runs/${runId}`);
  if (!res.ok) {
    throw new Error(`Run not found: ${res.status}`);
  }
  return (await res.json()) as Record<string, unknown>;
}
