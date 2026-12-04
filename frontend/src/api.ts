import type {
  AutoAnalyzeResult,
  BenchmarkReport,
  DatasetRecord,
  EvaluationResult,
} from "./types";

export const API_BASE_URL = (
  import.meta.env.VITE_API_BASE_URL ?? "http://127.0.0.1:8000"
).replace(/\/$/, "");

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

export function getDataset() {
  return request<DatasetRecord[]>("/dataset");
}

export function getEvaluations(imageId: string) {
  return request<EvaluationResult[]>(`/evaluations/${imageId}`);
}

export function autoAnalyzeImage(image: File) {
  const form = new FormData();
  form.append("image", image);
  return request<AutoAnalyzeResult>("/auto-analyze", { method: "POST", body: form });
}

export function saveDatasetRecord(image: File, analysis: AutoAnalyzeResult) {
  const form = new FormData();
  form.append("image", image);
  form.append("analysis", JSON.stringify(analysis));
  return request<DatasetRecord>("/dataset", { method: "POST", body: form });
}

export function updateReferenceAnswers(
  imageId: string,
  answers: Array<{ category: string; reference_answer: string }>,
) {
  return request<DatasetRecord>(`/dataset/${imageId}/reference-answers`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ answers }),
  });
}

export function verifyReferenceAnswers(imageId: string, categories: string[]) {
  return request<DatasetRecord>(`/dataset/${imageId}/verify`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ categories }),
  });
}

export function evaluateDatasetRecord(imageId: string) {
  return request<EvaluationResult>(`/evaluate/${imageId}`, { method: "POST" });
}
