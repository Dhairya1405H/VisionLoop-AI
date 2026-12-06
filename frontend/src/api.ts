import { normalizeApiBaseUrl } from "./apiBaseUrl";
import type {
  AIVerifyReferenceResponse,
  AuthStatusResponse,
  AuthTokenResponse,
  AuthUser,
  AutoAnalyzeResult,
  BenchmarkComparisonResponse,
  BenchmarkReport,
  BenchmarkSemanticEvaluationResponse,
  CreateUserRequest,
  DatasetRecord,
  EvaluationResult,
  LoginRequest,
  ModelAdapterStatus,
  OllamaModelStatusResponse,
  ProvisionalEvaluationResponse,
  ProvisionalModelId,
  SetupAdminRequest,
  SyntheticApprovedReference,
  SyntheticBatchResponse,
  SyntheticEvaluationRun,
  SyntheticEvaluationRunRequest,
  SyntheticEvaluationRunSummary,
  SyntheticGenerationRequest,
  SyntheticImageFamilyId,
  SyntheticReferenceEditRequest,
  SyntheticReviewHistoryItem,
  SyntheticReviewRequest,
  SyntheticSceneMetadata,
  SyntheticSceneSummary,
  UpdateUserRequest,
} from "./types";

export { normalizeApiBaseUrl };

export const API_BASE_URL = normalizeApiBaseUrl(
  import.meta.env.VITE_API_BASE_URL,
);

function safeText(value: unknown): string {
  return typeof value === "string" ? value : "";
}

function normalizeDatasetRecord(record: DatasetRecord): DatasetRecord {
  return {
    ...record,
    questions: record.questions.map((question) => ({
      ...question,
      proposed_reference_answer: safeText(question.proposed_reference_answer),
      reference_answer: safeText(question.reference_answer),
    })),
  };
}

const AUTH_TOKEN_STORAGE_KEY = "visionloop_auth_token";

export function getStoredAuthToken(): string | null {
  try {
    return window.localStorage.getItem(AUTH_TOKEN_STORAGE_KEY);
  } catch {
    return null;
  }
}

export function setStoredAuthToken(token: string | null): void {
  try {
    if (token) {
      window.localStorage.setItem(AUTH_TOKEN_STORAGE_KEY, token);
    } else {
      window.localStorage.removeItem(AUTH_TOKEN_STORAGE_KEY);
    }
  } catch {
    // Ignore storage failures in restricted contexts.
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const token = getStoredAuthToken();
  const headers = new Headers(init?.headers ?? {});
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }

  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers,
    });
  } catch {
    throw new Error(
      `Could not connect to the VisionLoop API at ${API_BASE_URL}. Start the backend and try again.`,
    );
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status}).`;
    try {
      const body = (await response.json()) as {
        detail?: string | Array<{ msg?: string }>;
      };
      if (typeof body.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      } else if (Array.isArray(body.detail) && body.detail.length > 0) {
        const messages = body.detail
          .map((item) => (typeof item?.msg === "string" ? item.msg : ""))
          .filter(Boolean);
        if (messages.length > 0) {
          detail = messages.join("; ");
        }
      }
    } catch {
      // Keep the HTTP status message when the response is not JSON.
    }
    const error = new Error(detail);
    Object.assign(error, { status: response.status });
    throw error;
  }
  return (await response.json()) as T;
}

export function getBenchmarkReport() {
  return request<BenchmarkReport>("/benchmark/report");
}

export function getBenchmarkComparison() {
  return request<BenchmarkComparisonResponse>("/benchmark/comparison");
}

export function evaluateBenchmarkSemantics() {
  return request<BenchmarkSemanticEvaluationResponse>(
    "/benchmark/comparison/semantic-evaluation",
    { method: "POST" },
  );
}

function familyRouteSegment(familyId: SyntheticImageFamilyId = "industrial_safety") {
  return familyId === "road_traffic_safety"
    ? "road-traffic-safety"
    : "industrial-safety";
}

export function getSyntheticScenes(
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<SyntheticSceneSummary[]>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/scenes`,
  );
}

export function generateSyntheticDataset(
  payload: SyntheticGenerationRequest,
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<SyntheticBatchResponse>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/generate`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}

export function getSyntheticScene(
  batchId: string,
  sceneId: string,
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<SyntheticSceneMetadata>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/${encodeURIComponent(batchId)}/${encodeURIComponent(sceneId)}`,
  );
}

export function getSyntheticSceneImageUrl(
  batchId: string,
  sceneId: string,
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return `${API_BASE_URL}/synthetic-datasets/${familyRouteSegment(familyId)}/${encodeURIComponent(batchId)}/${encodeURIComponent(sceneId)}/image`;
}

export function reviewSyntheticReference(
  batchId: string,
  sceneId: string,
  questionId: string,
  review: SyntheticReviewRequest,
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<SyntheticSceneMetadata>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/${encodeURIComponent(batchId)}/${encodeURIComponent(sceneId)}/questions/${encodeURIComponent(questionId)}/review`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(review),
    },
  );
}

export function editSyntheticReference(
  batchId: string,
  sceneId: string,
  questionId: string,
  payload: SyntheticReferenceEditRequest,
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<SyntheticSceneMetadata>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/${encodeURIComponent(batchId)}/${encodeURIComponent(sceneId)}/questions/${encodeURIComponent(questionId)}/reference`,
    {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}

export function getSyntheticReviewHistory(
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<SyntheticReviewHistoryItem[]>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/reviews`,
  );
}

export function getApprovedSyntheticReferences(
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<SyntheticApprovedReference[]>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/approved-references`,
  );
}

export function getSyntheticEvaluationModels() {
  return request<ModelAdapterStatus[]>("/synthetic-evaluations/models");
}

export function getSyntheticEvaluationRuns() {
  return request<SyntheticEvaluationRunSummary[]>("/synthetic-evaluations/runs");
}

export function getSyntheticEvaluationRun(runId: string) {
  return request<SyntheticEvaluationRun>(
    `/synthetic-evaluations/runs/${encodeURIComponent(runId)}`,
  );
}

export function runSyntheticEvaluation(payload: SyntheticEvaluationRunRequest) {
  return request<SyntheticEvaluationRun>("/synthetic-evaluations/runs", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function getAuthStatus() {
  return request<AuthStatusResponse>("/auth/status");
}

export function setupInitialAdmin(payload: SetupAdminRequest) {
  return request<AuthTokenResponse>("/auth/setup-admin", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function loginUser(payload: LoginRequest) {
  return request<AuthTokenResponse>("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function logoutUser() {
  return request<{ status: string }>("/auth/logout", { method: "POST" });
}

export function getAuthUsers() {
  return request<AuthUser[]>("/auth/users");
}

export function createAuthUser(payload: CreateUserRequest) {
  return request<AuthUser>("/auth/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function updateAuthUser(username: string, payload: UpdateUserRequest) {
  return request<AuthUser>(`/auth/users/${encodeURIComponent(username)}`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function aiVerifySyntheticReference(
  batchId: string,
  sceneId: string,
  questionId: string,
  familyId: SyntheticImageFamilyId = "industrial_safety",
) {
  return request<AIVerifyReferenceResponse>(
    `/synthetic-datasets/${familyRouteSegment(familyId)}/${encodeURIComponent(batchId)}/${encodeURIComponent(sceneId)}/questions/${encodeURIComponent(questionId)}/ai-verify`,
    {
      method: "POST",
    },
  );
}

export function getDataset() {
  return request<DatasetRecord[]>("/dataset").then((records) =>
    records.map(normalizeDatasetRecord),
  );
}

export function getDatasetImageUrl(imageId: string) {
  return `${API_BASE_URL}/dataset/${encodeURIComponent(imageId)}/image`;
}

export function getEvaluations(imageId: string) {
  return request<EvaluationResult[]>(`/evaluations/${imageId}`);
}

export function autoAnalyzeImage(image: File) {
  const form = new FormData();
  form.append("image", image);
  return request<AutoAnalyzeResult>("/auto-analyze", {
    method: "POST",
    body: form,
  }).then((result) => ({
    ...result,
    proposed_reference_answers: Array.isArray(result.proposed_reference_answers)
      ? result.proposed_reference_answers
      : [],
  }));
}

export function saveDatasetRecord(
  image: File,
  analysis: AutoAnalyzeResult,
  idempotencyKey: string,
) {
  const form = new FormData();
  form.append("image", image);
  form.append("idempotency_key", idempotencyKey);
  form.append(
    "analysis",
    JSON.stringify({
      image_description: analysis.image_description,
      questions: analysis.questions.map(({ category, question }) => ({
        category,
        question,
      })),
      answers: analysis.answers.map(({ category, question, answer }) => ({
        category,
        question,
        answer,
      })),
      proposed_reference_answers: (analysis.proposed_reference_answers ?? []).map(
        ({ category, question, answer }) => ({
          category,
          question,
          answer,
        }),
      ),
    }),
  );
  return request<DatasetRecord>("/dataset", {
    method: "POST",
    body: form,
  }).then(normalizeDatasetRecord);
}

export function updateReferenceAnswers(
  imageId: string,
  answers: Array<{ category: string; reference_answer: string }>,
) {
  return request<DatasetRecord>(`/dataset/${imageId}/reference-answers`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answers }),
  }).then(normalizeDatasetRecord);
}

export function verifyReferenceAnswers(imageId: string, categories: string[]) {
  return request<DatasetRecord>(`/dataset/${imageId}/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ categories }),
  }).then(normalizeDatasetRecord);
}

export function approveProposedReferences(imageId: string, categories: string[]) {
  return request<DatasetRecord>(`/dataset/${imageId}/approve-proposed-references`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ categories }),
  }).then(normalizeDatasetRecord);
}

export function evaluateDatasetRecord(imageId: string) {
  return request<EvaluationResult>(`/evaluate/${imageId}`, { method: "POST" });
}

export function getOllamaModelStatus() {
  return request<OllamaModelStatusResponse>("/models/status");
}

export function evaluateProvisionalModels(
  imageId: string,
  models: ProvisionalModelId[] = ["base_qwen", "lora_qwen"],
) {
  return request<ProvisionalEvaluationResponse>(
    `/evaluate-provisional/${imageId}`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ models }),
    },
  );
}
