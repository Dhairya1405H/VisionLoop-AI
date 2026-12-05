import type {
  AutoAnalyzeResult,
  BenchmarkComparisonResponse,
  BenchmarkReport,
  BenchmarkSemanticEvaluationResponse,
  DatasetRecord,
  EvaluationResult,
  OllamaModelStatusResponse,
  ProvisionalEvaluationResponse,
  ProvisionalModelId,
} from "./types";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8001"
).replace(/\/$/, "");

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

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, init);
  } catch {
    throw new Error(
      `Could not connect to the VisionLoop API at ${API_BASE_URL}. Start the backend and try again.`,
    );
  }

  if (!response.ok) {
    let detail = `Request failed (${response.status}).`;
    try {
      const body = (await response.json()) as { detail?: string };
      if (body.detail) detail = body.detail;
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
