import { useEffect, useMemo, useRef, useState } from "react";
import {
  AlertCircle,
  BarChart3,
  CheckCircle2,
  Clock3,
  Download,
  GitCompareArrows,
  LoaderCircle,
  Play,
  RefreshCw,
  ShieldAlert,
  XCircle,
} from "lucide-react";
import {
  getApprovedSyntheticReferences,
  getSyntheticEvaluationModels,
  getSyntheticEvaluationRun,
  getSyntheticEvaluationRuns,
  runSyntheticEvaluation,
} from "./api";
import type {
  ModelAdapterStatus,
  SyntheticApprovedReference,
  SyntheticEvaluationRun,
  SyntheticEvaluationRunSummary,
  SyntheticEvaluationVerdict,
  SyntheticImageFamilyId,
} from "./types";

const EVAL_FAMILY_OPTIONS: Array<{ id: SyntheticImageFamilyId; label: string }> = [
  { id: "industrial_safety", label: "Industrial Safety & Equipment Inspection" },
  { id: "road_traffic_safety", label: "Road Traffic & Driving Safety" },
];

type LoadState = "loading" | "ready" | "error";
type VerdictFilter = "ALL" | SyntheticEvaluationVerdict;
type EvalTab = "run" | "compare";
type CompareChangeFilter = "ALL" | "CHANGED" | "IMPROVED" | "REGRESSED" | "UNCHANGED";
type ChangeOutcome = "Improved" | "Regressed" | "Changed" | "Unchanged" | "N/A";

function formatSignedPercentDelta(before: number, after: number) {
  const diff = (after - before) * 100;
  if (Math.abs(diff) < 0.05) return "0.0%";
  return `${diff > 0 ? "+" : ""}${diff.toFixed(1)}%`;
}

function metricChange(before: number | null, after: number | null): ChangeOutcome {
  if (before === null || after === null) return "N/A";
  if (after - before > 0.0005) return "Improved";
  if (after - before < -0.0005) return "Regressed";
  return "Unchanged";
}

function verdictRank(verdict: SyntheticEvaluationVerdict): number {
  if (verdict === "CORRECT") return 3;
  if (verdict === "PARTIAL") return 2;
  if (verdict === "INCORRECT") return 1;
  return 0;
}

function changeBadgeClass(outcome: ChangeOutcome) {
  if (outcome === "Improved") return "status-approved";
  if (outcome === "Regressed") return "status-rejected";
  if (outcome === "Changed") return "status-pending";
  return "eval-status-neutral";
}

function escapeCsvCell(value: unknown): string {
  if (value === null || value === undefined) return "";
  const text = String(value);
  if (/[",\r\n]/.test(text)) {
    return `"${text.replaceAll('"', '""')}"`;
  }
  return text;
}

function buildCsvContent(headers: string[], rows: Array<Array<unknown>>): string {
  const headerLine = headers.map(escapeCsvCell).join(",");
  const dataLines = rows.map((row) => row.map(escapeCsvCell).join(","));
  return [headerLine, ...dataLines].join("\r\n") + "\r\n";
}

function triggerFileDownload(filename: string, content: string, mimeType: string) {
  const blob = new Blob([content], { type: mimeType });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

function exportSingleRunCsv(run: SyntheticEvaluationRun): string {
  const headers = [
    "row_type",
    "run_id",
    "created_at",
    "dataset_family",
    "batch_ids",
    "approved_reference_count",
    "scene_count",
    "semantic_judging_status",
    "model_id",
    "model_name",
    "provider_model",
    "model_status",
    "exact_accuracy",
    "normalized_accuracy",
    "semantic_average_score",
    "correct_count",
    "partial_count",
    "incorrect_count",
    "error_count",
    "category",
    "batch_id",
    "scene_id",
    "question_id",
    "question",
    "reference_answer",
    "predicted_answer",
    "exact_match",
    "normalized_match",
    "semantic_score",
    "verdict",
    "error_message",
  ];
  const rows: Array<Array<unknown>> = [];
  const batchIds = run.configuration.batch_ids.join(";");

  for (const summary of run.model_summaries) {
    rows.push([
      "model_summary",
      run.run_id,
      run.created_at,
      run.dataset_family,
      batchIds,
      run.configuration.approved_reference_count,
      run.configuration.scene_count,
      run.semantic_judging_status,
      summary.model_id,
      summary.model_name,
      summary.provider_model,
      summary.status,
      summary.exact_accuracy,
      summary.normalized_accuracy,
      summary.semantic_average_score,
      summary.correct_count,
      summary.partial_count,
      summary.incorrect_count,
      summary.error_count,
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      "",
      summary.error ?? "",
    ]);

    for (const cat of summary.per_category) {
      rows.push([
        "category_summary",
        run.run_id,
        run.created_at,
        run.dataset_family,
        batchIds,
        run.configuration.approved_reference_count,
        run.configuration.scene_count,
        run.semantic_judging_status,
        summary.model_id,
        summary.model_name,
        summary.provider_model,
        summary.status,
        cat.exact_accuracy,
        cat.normalized_accuracy,
        "",
        cat.correct_count,
        cat.partial_count,
        cat.incorrect_count,
        cat.error_count,
        cat.category,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        "",
      ]);
    }
  }

  for (const item of run.question_comparisons) {
    for (const summary of run.model_summaries) {
      const ans = item.model_results[summary.model_id];
      if (!ans) continue;
      rows.push([
        "question_result",
        run.run_id,
        run.created_at,
        run.dataset_family,
        batchIds,
        run.configuration.approved_reference_count,
        run.configuration.scene_count,
        run.semantic_judging_status,
        summary.model_id,
        summary.model_name,
        summary.provider_model,
        ans.inference_status,
        "",
        "",
        "",
        "",
        "",
        "",
        "",
        item.category,
        item.batch_id,
        item.scene_id,
        item.question_id,
        item.question,
        item.reference_answer,
        ans.predicted_answer,
        ans.exact_match,
        ans.normalized_match,
        ans.semantic_score,
        ans.verdict,
        ans.error_message ?? "",
      ]);
    }
  }

  return buildCsvContent(headers, rows);
}

function percent(value: number) {
  return `${(value * 100).toFixed(1)}%`;
}

function EvalStateMessage({
  state,
  title,
  message,
  onRetry,
}: {
  state: "loading" | "error" | "empty";
  title: string;
  message: string;
  onRetry?: () => void;
}) {
  const Icon =
    state === "loading" ? LoaderCircle : state === "error" ? AlertCircle : Clock3;
  return (
    <div
      className={`state-message state-${state}`}
      role={state === "error" ? "alert" : undefined}
    >
      <span className="state-icon">
        <Icon size={20} className={state === "loading" ? "spin" : ""} />
      </span>
      <div>
        <strong>{title}</strong>
        <p>{message}</p>
        {onRetry && (
          <button className="text-button" onClick={onRetry}>
            <RefreshCw size={14} /> Retry
          </button>
        )}
      </div>
    </div>
  );
}

export default function ModelEvaluation() {
  const [activeTab, setActiveTab] = useState<EvalTab>("run");
  const [datasetFamily, setDatasetFamily] = useState<SyntheticImageFamilyId>("industrial_safety");
  const [models, setModels] = useState<ModelAdapterStatus[]>([]);
  const [selectedModels, setSelectedModels] = useState<string[]>([]);
  const [approvedRefs, setApprovedRefs] = useState<SyntheticApprovedReference[]>([]);
  const [selectedBatches, setSelectedBatches] = useState<string[]>([]);
  const [includeSemantic, setIncludeSemantic] = useState(true);

  const [configState, setConfigState] = useState<LoadState>("loading");
  const [configError, setConfigError] = useState("");

  const [runs, setRuns] = useState<SyntheticEvaluationRunSummary[]>([]);
  const [runsState, setRunsState] = useState<LoadState>("loading");
  const [runsError, setRunsError] = useState("");

  const [activeRun, setActiveRun] = useState<SyntheticEvaluationRun | null>(null);
  const [runDetailState, setRunDetailState] = useState<LoadState>("ready");
  const [runDetailError, setRunDetailError] = useState("");

  const [compareRunAId, setCompareRunAId] = useState("");
  const [compareRunBId, setCompareRunBId] = useState("");
  const [compareRunA, setCompareRunA] = useState<SyntheticEvaluationRun | null>(null);
  const [compareRunB, setCompareRunB] = useState<SyntheticEvaluationRun | null>(null);
  const [compareState, setCompareState] = useState<LoadState>("ready");
  const [compareError, setCompareError] = useState("");
  const [compareFilter, setCompareFilter] = useState<CompareChangeFilter>("ALL");

  const [isRunning, setIsRunning] = useState(false);
  const [runSubmitError, setRunSubmitError] = useState("");
  const [verdictFilter, setVerdictFilter] = useState<VerdictFilter>("ALL");
  const runRequestId = useRef(0);
  const compareRequestId = useRef(0);
  const configRequestId = useRef(0);

  const batchStats = useMemo(() => {
    const map = new Map<string, { batchId: string; sceneIds: Set<string>; count: number }>();
    for (const ref of approvedRefs) {
      const existing = map.get(ref.batch_id) ?? {
        batchId: ref.batch_id,
        sceneIds: new Set<string>(),
        count: 0,
      };
      existing.sceneIds.add(ref.scene_id);
      existing.count += 1;
      map.set(ref.batch_id, existing);
    }
    return Array.from(map.values()).map((item) => ({
      batchId: item.batchId,
      sceneCount: item.sceneIds.size,
      questionCount: item.count,
    }));
  }, [approvedRefs]);

  async function loadConfigData(targetFamily = datasetFamily) {
    const requestId = ++configRequestId.current;
    setConfigState("loading");
    setConfigError("");
    try {
      const [modelList, approvedList] = await Promise.all([
        getSyntheticEvaluationModels(),
        getApprovedSyntheticReferences(targetFamily),
      ]);
      if (requestId !== configRequestId.current) return;
      setModels(modelList);
      setApprovedRefs(approvedList);
      setSelectedModels((current) => {
        if (current.length > 0) return current;
        const firstAvailable = modelList.find((m) => m.available);
        return firstAvailable ? [firstAvailable.model_id] : [];
      });
      setConfigState("ready");
    } catch (error) {
      if (requestId !== configRequestId.current) return;
      setConfigError(
        error instanceof Error ? error.message : "Could not load model and dataset configuration.",
      );
      setConfigState("error");
    }
  }

  function handleFamilyChange(nextFamily: SyntheticImageFamilyId) {
    if (nextFamily === datasetFamily) return;
    configRequestId.current += 1;
    runRequestId.current += 1;
    setDatasetFamily(nextFamily);
    setApprovedRefs([]);
    setSelectedBatches([]);
    setRunSubmitError("");
    setConfigState("loading");
    if (activeRun && activeRun.dataset_family !== nextFamily) {
      const matchingRun = runs.find((item) => item.dataset_family === nextFamily);
      if (matchingRun) {
        void openRun(matchingRun.run_id);
      } else {
        setActiveRun(null);
        setRunDetailError("");
        setRunDetailState("ready");
      }
    }
  }

  async function loadRuns(autoSelectLatest = false) {
    setRunsState("loading");
    setRunsError("");
    try {
      const list = await getSyntheticEvaluationRuns();
      setRuns(list);
      setRunsState("ready");
      if (list.length >= 2) {
        setCompareRunAId((current) =>
          current && list.some((item) => item.run_id === current) ? current : list[1].run_id,
        );
        setCompareRunBId((current) =>
          current && list.some((item) => item.run_id === current) ? current : list[0].run_id,
        );
      }
      if (autoSelectLatest && list.length > 0) {
        void openRun(list[0].run_id);
      }
    } catch (error) {
      setRunsError(error instanceof Error ? error.message : "Could not load evaluation run history.");
      setRunsState("error");
    }
  }

  async function loadComparisonRuns(runAId: string, runBId: string) {
    if (!runAId || !runBId || runAId === runBId) {
      setCompareRunA(null);
      setCompareRunB(null);
      setCompareState("ready");
      setCompareError("");
      return;
    }
    const requestId = ++compareRequestId.current;
    setCompareState("loading");
    setCompareError("");
    try {
      const [runA, runB] = await Promise.all([
        getSyntheticEvaluationRun(runAId),
        getSyntheticEvaluationRun(runBId),
      ]);
      if (requestId !== compareRequestId.current) return;
      setCompareRunA(runA);
      setCompareRunB(runB);
      setCompareState("ready");
    } catch (error) {
      if (requestId !== compareRequestId.current) return;
      setCompareError(error instanceof Error ? error.message : "Could not load runs for comparison.");
      setCompareState("error");
    }
  }

  async function openRun(runId: string) {
    const requestId = ++runRequestId.current;
    setRunDetailState("loading");
    setRunDetailError("");
    try {
      const detail = await getSyntheticEvaluationRun(runId);
      if (requestId !== runRequestId.current) return;
      setActiveRun(detail);
      setRunDetailState("ready");
    } catch (error) {
      if (requestId !== runRequestId.current) return;
      setRunDetailError(error instanceof Error ? error.message : "Could not load evaluation run.");
      setRunDetailState("error");
    }
  }

  useEffect(() => {
    setSelectedBatches([]);
    void loadConfigData(datasetFamily);
  }, [datasetFamily]);

  useEffect(() => {
    void loadRuns(true);
  }, []);

  useEffect(() => {
    if (activeTab === "compare") {
      void loadComparisonRuns(compareRunAId, compareRunBId);
    }
  }, [activeTab, compareRunAId, compareRunBId]);

  function toggleModel(modelId: string) {
    setSelectedModels((current) =>
      current.includes(modelId)
        ? current.filter((item) => item !== modelId)
        : [...current, modelId],
    );
  }

  function toggleBatch(batchId: string) {
    setSelectedBatches((current) =>
      current.includes(batchId)
        ? current.filter((item) => item !== batchId)
        : [...current, batchId],
    );
  }

  async function handleStartEvaluation() {
    if (selectedModels.length === 0 || approvedRefs.length === 0 || isRunning) {
      return;
    }
    setIsRunning(true);
    setRunSubmitError("");
    try {
      const created = await runSyntheticEvaluation({
        dataset_family: datasetFamily,
        model_ids: selectedModels,
        batch_ids: selectedBatches.length > 0 ? selectedBatches : undefined,
        include_semantic_scoring: includeSemantic,
      });
      setActiveRun(created);
      setRunDetailState("ready");
      await loadRuns(false);
    } catch (error) {
      setRunSubmitError(
        error instanceof Error ? error.message : "Evaluation run failed.",
      );
    } finally {
      setIsRunning(false);
    }
  }

  const allCategories = useMemo(() => {
    if (!activeRun) return [];
    const set = new Set<string>();
    for (const summary of activeRun.model_summaries) {
      for (const cat of summary.per_category) {
        set.add(cat.category);
      }
    }
    return Array.from(set).sort();
  }, [activeRun]);

  const filteredQuestions = useMemo(() => {
    if (!activeRun) return [];
    if (verdictFilter === "ALL") return activeRun.question_comparisons;
    return activeRun.question_comparisons.filter((item) =>
      Object.values(item.model_results).some((res) => res.verdict === verdictFilter),
    );
  }, [activeRun, verdictFilter]);

  const compareModels = useMemo(() => {
    if (!compareRunA || !compareRunB) return [];
    const seen = new Set<string>();
    const ids: string[] = [];
    for (const item of [...compareRunA.model_summaries, ...compareRunB.model_summaries]) {
      if (!seen.has(item.model_id)) {
        seen.add(item.model_id);
        ids.push(item.model_id);
      }
    }
    return ids.map((modelId) => ({
      modelId,
      summaryA: compareRunA.model_summaries.find((m) => m.model_id === modelId) ?? null,
      summaryB: compareRunB.model_summaries.find((m) => m.model_id === modelId) ?? null,
    }));
  }, [compareRunA, compareRunB]);

  const compareCategories = useMemo(() => {
    const set = new Set<string>();
    for (const row of compareModels) {
      for (const cat of row.summaryA?.per_category ?? []) set.add(cat.category);
      for (const cat of row.summaryB?.per_category ?? []) set.add(cat.category);
    }
    return Array.from(set).sort();
  }, [compareModels]);

  const compareQuestions = useMemo(() => {
    if (!compareRunA || !compareRunB) return [];
    const keyOf = (q: { batch_id: string; scene_id: string; question_id: string }) =>
      `${q.batch_id}/${q.scene_id}/${q.question_id}`;
    const mapA = new Map(compareRunA.question_comparisons.map((q) => [keyOf(q), q]));
    const mapB = new Map(compareRunB.question_comparisons.map((q) => [keyOf(q), q]));
    const keys: string[] = [];
    const seen = new Set<string>();
    for (const q of [...compareRunA.question_comparisons, ...compareRunB.question_comparisons]) {
      const k = keyOf(q);
      if (!seen.has(k)) {
        seen.add(k);
        keys.push(k);
      }
    }

    return keys.map((key) => {
      const qA = mapA.get(key) ?? null;
      const qB = mapB.get(key) ?? null;
      const ref = qB ?? qA!;
      const modelDiffs = compareModels.map(({ modelId }) => {
        const ansA = qA?.model_results[modelId] ?? null;
        const ansB = qB?.model_results[modelId] ?? null;
        let outcome: ChangeOutcome = "N/A";
        if (ansA && ansB) {
          const rankA = verdictRank(ansA.verdict);
          const rankB = verdictRank(ansB.verdict);
          if (rankB > rankA) outcome = "Improved";
          else if (rankB < rankA) outcome = "Regressed";
          else if ((ansA.predicted_answer ?? "") !== (ansB.predicted_answer ?? "")) outcome = "Changed";
          else outcome = "Unchanged";
        }
        return { modelId, ansA, ansB, outcome };
      });
      const hasImproved = modelDiffs.some((d) => d.outcome === "Improved");
      const hasRegressed = modelDiffs.some((d) => d.outcome === "Regressed");
      const hasChanged = modelDiffs.some((d) => d.outcome !== "Unchanged" && d.outcome !== "N/A");
      return { key, ref, qA, qB, modelDiffs, hasImproved, hasRegressed, hasChanged };
    });
  }, [compareRunA, compareRunB, compareModels]);

  const filteredCompareQuestions = useMemo(() => {
    if (compareFilter === "ALL") return compareQuestions;
    if (compareFilter === "CHANGED") return compareQuestions.filter((q) => q.hasChanged);
    if (compareFilter === "IMPROVED") return compareQuestions.filter((q) => q.hasImproved);
    if (compareFilter === "REGRESSED") return compareQuestions.filter((q) => q.hasRegressed);
    return compareQuestions.filter((q) => !q.hasChanged);
  }, [compareQuestions, compareFilter]);

  function handleExportActiveRunJson() {
    if (!activeRun) return;
    triggerFileDownload(
      `visionloop-eval-${activeRun.run_id.slice(0, 8)}.json`,
      JSON.stringify(activeRun, null, 2) + "\n",
      "application/json;charset=utf-8",
    );
  }

  function handleExportActiveRunCsv() {
    if (!activeRun) return;
    triggerFileDownload(
      `visionloop-eval-${activeRun.run_id.slice(0, 8)}.csv`,
      exportSingleRunCsv(activeRun),
      "text/csv;charset=utf-8",
    );
  }

  function buildComparisonExportPayload() {
    if (!compareRunA || !compareRunB) return null;
    return {
      exported_at: new Date().toISOString(),
      run_a: {
        run_id: compareRunA.run_id,
        created_at: compareRunA.created_at,
        dataset_family: compareRunA.dataset_family,
        configuration: compareRunA.configuration,
        semantic_judging_status: compareRunA.semantic_judging_status,
      },
      run_b: {
        run_id: compareRunB.run_id,
        created_at: compareRunB.created_at,
        dataset_family: compareRunB.dataset_family,
        configuration: compareRunB.configuration,
        semantic_judging_status: compareRunB.semantic_judging_status,
      },
      model_comparisons: compareModels.map(({ modelId, summaryA, summaryB }) => ({
        model_id: modelId,
        model_name: summaryB?.model_name ?? summaryA?.model_name ?? modelId,
        status_a: summaryA?.status ?? null,
        status_b: summaryB?.status ?? null,
        exact_accuracy_a: summaryA?.exact_accuracy ?? null,
        exact_accuracy_b: summaryB?.exact_accuracy ?? null,
        exact_outcome: metricChange(summaryA?.exact_accuracy ?? null, summaryB?.exact_accuracy ?? null),
        normalized_accuracy_a: summaryA?.normalized_accuracy ?? null,
        normalized_accuracy_b: summaryB?.normalized_accuracy ?? null,
        normalized_outcome: metricChange(
          summaryA?.normalized_accuracy ?? null,
          summaryB?.normalized_accuracy ?? null,
        ),
        semantic_average_a: summaryA?.semantic_average_score ?? null,
        semantic_average_b: summaryB?.semantic_average_score ?? null,
        counts_a: summaryA
          ? {
              correct: summaryA.correct_count,
              partial: summaryA.partial_count,
              incorrect: summaryA.incorrect_count,
              error: summaryA.error_count,
            }
          : null,
        counts_b: summaryB
          ? {
              correct: summaryB.correct_count,
              partial: summaryB.partial_count,
              incorrect: summaryB.incorrect_count,
              error: summaryB.error_count,
            }
          : null,
      })),
      category_comparisons: compareCategories.flatMap((category) =>
        compareModels.map(({ modelId, summaryA, summaryB }) => {
          const catA = summaryA?.per_category.find((c) => c.category === category) ?? null;
          const catB = summaryB?.per_category.find((c) => c.category === category) ?? null;
          return {
            category,
            model_id: modelId,
            normalized_accuracy_a: catA?.normalized_accuracy ?? null,
            normalized_accuracy_b: catB?.normalized_accuracy ?? null,
            outcome: metricChange(catA?.normalized_accuracy ?? null, catB?.normalized_accuracy ?? null),
          };
        }),
      ),
      question_differences: compareQuestions.map((item) => ({
        batch_id: item.ref.batch_id,
        scene_id: item.ref.scene_id,
        question_id: item.ref.question_id,
        category: item.ref.category,
        question: item.ref.question,
        reference_answer: item.ref.reference_answer,
        models: item.modelDiffs.map(({ modelId, ansA, ansB, outcome }) => ({
          model_id: modelId,
          predicted_answer_a: ansA?.predicted_answer ?? null,
          verdict_a: ansA?.verdict ?? null,
          error_a: ansA?.error_message ?? null,
          predicted_answer_b: ansB?.predicted_answer ?? null,
          verdict_b: ansB?.verdict ?? null,
          error_b: ansB?.error_message ?? null,
          outcome,
        })),
      })),
    };
  }

  function handleExportComparisonJson() {
    const payload = buildComparisonExportPayload();
    if (!payload || !compareRunA || !compareRunB) return;
    triggerFileDownload(
      `visionloop-compare-${compareRunA.run_id.slice(0, 8)}-vs-${compareRunB.run_id.slice(0, 8)}.json`,
      JSON.stringify(payload, null, 2) + "\n",
      "application/json;charset=utf-8",
    );
  }

  function handleExportComparisonCsv() {
    if (!compareRunA || !compareRunB) return;
    const headers = [
      "row_type",
      "run_a_id",
      "run_b_id",
      "model_id",
      "model_name",
      "status_a",
      "status_b",
      "category",
      "batch_id",
      "scene_id",
      "question_id",
      "question",
      "reference_answer",
      "exact_accuracy_a",
      "exact_accuracy_b",
      "normalized_accuracy_a",
      "normalized_accuracy_b",
      "semantic_avg_a",
      "semantic_avg_b",
      "counts_a",
      "counts_b",
      "answer_a",
      "verdict_a",
      "answer_b",
      "verdict_b",
      "outcome",
    ];
    const rows: Array<Array<unknown>> = [];

    for (const { modelId, summaryA, summaryB } of compareModels) {
      const displayName = summaryB?.model_name ?? summaryA?.model_name ?? modelId;
      rows.push([
        "model_comparison",
        compareRunA.run_id,
        compareRunB.run_id,
        modelId,
        displayName,
        summaryA?.status ?? "",
        summaryB?.status ?? "",
        "",
        "",
        "",
        "",
        "",
        "",
        summaryA?.exact_accuracy ?? "",
        summaryB?.exact_accuracy ?? "",
        summaryA?.normalized_accuracy ?? "",
        summaryB?.normalized_accuracy ?? "",
        summaryA?.semantic_average_score ?? "",
        summaryB?.semantic_average_score ?? "",
        summaryA
          ? `${summaryA.correct_count}/${summaryA.partial_count}/${summaryA.incorrect_count}/${summaryA.error_count}`
          : "",
        summaryB
          ? `${summaryB.correct_count}/${summaryB.partial_count}/${summaryB.incorrect_count}/${summaryB.error_count}`
          : "",
        "",
        "",
        "",
        "",
        metricChange(summaryA?.normalized_accuracy ?? null, summaryB?.normalized_accuracy ?? null),
      ]);
    }

    for (const category of compareCategories) {
      for (const { modelId, summaryA, summaryB } of compareModels) {
        const catA = summaryA?.per_category.find((c) => c.category === category) ?? null;
        const catB = summaryB?.per_category.find((c) => c.category === category) ?? null;
        rows.push([
          "category_comparison",
          compareRunA.run_id,
          compareRunB.run_id,
          modelId,
          summaryB?.model_name ?? summaryA?.model_name ?? modelId,
          "",
          "",
          category,
          "",
          "",
          "",
          "",
          "",
          catA?.exact_accuracy ?? "",
          catB?.exact_accuracy ?? "",
          catA?.normalized_accuracy ?? "",
          catB?.normalized_accuracy ?? "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          "",
          metricChange(catA?.normalized_accuracy ?? null, catB?.normalized_accuracy ?? null),
        ]);
      }
    }

    for (const item of compareQuestions) {
      for (const { modelId, ansA, ansB, outcome } of item.modelDiffs) {
        rows.push([
          "question_difference",
          compareRunA.run_id,
          compareRunB.run_id,
          modelId,
          ansB?.model_name ?? ansA?.model_name ?? modelId,
          ansA?.inference_status ?? "",
          ansB?.inference_status ?? "",
          item.ref.category,
          item.ref.batch_id,
          item.ref.scene_id,
          item.ref.question_id,
          item.ref.question,
          item.ref.reference_answer,
          "",
          "",
          "",
          "",
          ansA?.semantic_score ?? "",
          ansB?.semantic_score ?? "",
          "",
          "",
          ansA ? (ansA.predicted_answer ?? ansA.error_message ?? "") : "",
          ansA?.verdict ?? "",
          ansB ? (ansB.predicted_answer ?? ansB.error_message ?? "") : "",
          ansB?.verdict ?? "",
          outcome,
        ]);
      }
    }

    triggerFileDownload(
      `visionloop-compare-${compareRunA.run_id.slice(0, 8)}-vs-${compareRunB.run_id.slice(0, 8)}.csv`,
      buildCsvContent(headers, rows),
      "text/csv;charset=utf-8",
    );
  }

  return (
    <div className="eval-page-layout">
      <aside className="eval-sidebar">
        <section className="panel eval-config-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">PHASE 3 PIPELINE</span>
              <h2>Run evaluation</h2>
            </div>
            <button
              className="icon-button"
              aria-label="Refresh models and approved datasets"
              onClick={() => void loadConfigData()}
            >
              <RefreshCw size={15} />
            </button>
          </div>

          {configState === "loading" && (
            <EvalStateMessage
              state="loading"
              title="Checking adapters"
              message="Querying local Ollama and approved references…"
            />
          )}
          {configState === "error" && (
            <EvalStateMessage
              state="error"
              title="Configuration unavailable"
              message={configError}
              onRetry={() => void loadConfigData()}
            />
          )}
          {configState === "ready" && (
            <div className="eval-config-body">
              <label className="synthetic-field synthetic-family-select">
                <span>0. Image family</span>
                <select
                  value={datasetFamily}
                  onChange={(event) =>
                    handleFamilyChange(event.target.value as SyntheticImageFamilyId)
                  }
                >
                  {EVAL_FAMILY_OPTIONS.map((opt) => (
                    <option key={opt.id} value={opt.id}>
                      {opt.label}
                    </option>
                  ))}
                </select>
              </label>

              <div className="eval-section">
                <span className="eval-section-label">1. Select model adapters</span>
                <div className="eval-checklist">
                  {models.map((model) => {
                    const checked = selectedModels.includes(model.model_id);
                    return (
                      <label
                        key={model.model_id}
                        className={`eval-check-card ${checked ? "is-checked" : ""} ${!model.available ? "is-unavailable" : ""}`}
                      >
                        <input
                          type="checkbox"
                          checked={checked}
                          onChange={() => toggleModel(model.model_id)}
                        />
                        <div className="eval-check-info">
                          <div className="eval-check-title">
                            <strong>{model.model_name}</strong>
                            <span
                              className={`status-pill ${model.available ? "status-approved" : "status-rejected"}`}
                            >
                              {model.available ? "Available" : "Unavailable"}
                            </span>
                          </div>
                          <small>
                            {model.provider} · {model.provider_model}
                          </small>
                          {model.error && <small className="eval-model-error">{model.error}</small>}
                        </div>
                      </label>
                    );
                  })}
                </div>
              </div>

              <div className="eval-section">
                <span className="eval-section-label">
                  2. Approved synthetic datasets ({approvedRefs.length} approved references)
                </span>
                {batchStats.length === 0 ? (
                  <p className="synthetic-no-evidence">
                    No approved synthetic references exist yet. Approve questions in Synthetic Review first; pending and rejected references are excluded.
                  </p>
                ) : (
                  <div className="eval-checklist">
                    {batchStats.map((batch) => {
                      const checked = selectedBatches.includes(batch.batchId);
                      return (
                        <label
                          key={batch.batchId}
                          className={`eval-check-card ${checked ? "is-checked" : ""}`}
                        >
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={() => toggleBatch(batch.batchId)}
                          />
                          <div className="eval-check-info">
                            <strong>{batch.batchId}</strong>
                            <small>
                              {batch.sceneCount} scenes · {batch.questionCount} approved questions
                            </small>
                          </div>
                        </label>
                      );
                    })}
                    <small className="eval-hint">
                      {selectedBatches.length === 0
                        ? "All approved batches will be evaluated."
                        : `${selectedBatches.length} batch(es) selected.`}
                    </small>
                  </div>
                )}
              </div>

              <label className="synthetic-evidence-check">
                <input
                  type="checkbox"
                  checked={includeSemantic}
                  onChange={(event) => setIncludeSemantic(event.target.checked)}
                />
                <span>
                  Include supplementary local semantic judging (automated LLM-as-judge, distinct from ground truth).
                </span>
              </label>

              {runSubmitError && (
                <p className="synthetic-review-error" role="alert">
                  {runSubmitError}
                </p>
              )}

              <button
                className="primary-button eval-run-button"
                disabled={isRunning || selectedModels.length === 0 || approvedRefs.length === 0}
                onClick={() => void handleStartEvaluation()}
              >
                {isRunning ? (
                  <>
                    <LoaderCircle size={15} className="spin" /> Running evaluation…
                  </>
                ) : (
                  <>
                    <Play size={15} /> Start evaluation
                  </>
                )}
              </button>
            </div>
          )}
        </section>

        <section className="panel eval-history-panel">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">REPRODUCIBILITY</span>
              <h2>Saved runs</h2>
            </div>
            <button
              className="icon-button"
              aria-label="Refresh saved runs"
              onClick={() => void loadRuns(false)}
            >
              <RefreshCw size={15} />
            </button>
          </div>
          {runsState === "loading" && (
            <EvalStateMessage state="loading" title="Loading runs" message="Reading saved run history…" />
          )}
          {runsState === "error" && (
            <EvalStateMessage
              state="error"
              title="Run history unavailable"
              message={runsError}
              onRetry={() => void loadRuns(false)}
            />
          )}
          {runsState === "ready" && runs.length === 0 && (
            <EvalStateMessage
              state="empty"
              title="No evaluation runs yet"
              message="Start an evaluation to record reproducible results."
            />
          )}
          {runsState === "ready" && runs.length > 0 && (
            <div className="eval-run-list">
              {runs.map((run) => (
                <button
                  key={run.run_id}
                  className={`synthetic-scene-option ${activeTab === "run" && activeRun?.run_id === run.run_id ? "is-selected" : ""}`}
                  onClick={() => {
                    setActiveTab("run");
                    void openRun(run.run_id);
                  }}
                >
                  <span className="synthetic-scene-option-title">
                    <strong>{run.run_id.slice(0, 8)}</strong>
                    <small>{new Date(run.created_at).toLocaleString()}</small>
                  </span>
                  <small className="synthetic-scene-family">
                    {run.dataset_family.replaceAll("_", " ")} · {run.model_ids.join(", ")} · {run.approved_reference_count} questions
                  </small>
                  <span className="synthetic-counts">
                    {Object.entries(run.model_accuracies).map(([modelId, acc]) => (
                      <span key={modelId} className="status-approved">
                        {modelId}: {percent(acc)}
                      </span>
                    ))}
                  </span>
                </button>
              ))}
            </div>
          )}
        </section>
      </aside>

      <section className="panel eval-main-panel">
        <div className="synthetic-view-tabs" role="tablist" aria-label="Evaluation views">
          <button
            role="tab"
            aria-selected={activeTab === "run"}
            className={`synthetic-view-tab ${activeTab === "run" ? "is-active" : ""}`}
            onClick={() => setActiveTab("run")}
          >
            Run details
          </button>
          <button
            role="tab"
            aria-selected={activeTab === "compare"}
            className={`synthetic-view-tab ${activeTab === "compare" ? "is-active" : ""}`}
            onClick={() => setActiveTab("compare")}
          >
            <GitCompareArrows size={13} /> Compare runs
          </button>
        </div>

        {activeTab === "compare" && (
          <div className="eval-results-body">
            <div className="panel-heading synthetic-main-heading">
              <div>
                <span className="eyebrow">HISTORICAL COMPARISON</span>
                <h2>Compare saved evaluation runs</h2>
                <p>Compare two immutable evaluation runs side-by-side across models, categories, and individual questions.</p>
              </div>
              {compareRunAId && compareRunBId && compareRunAId !== compareRunBId && (
                <div className="eval-header-actions">
                  {compareState === "ready" && compareRunA && compareRunB && (
                    <>
                      <button
                        type="button"
                        className="secondary-button eval-export-button"
                        onClick={handleExportComparisonJson}
                      >
                        <Download size={14} /> Export JSON
                      </button>
                      <button
                        type="button"
                        className="secondary-button eval-export-button"
                        onClick={handleExportComparisonCsv}
                      >
                        <Download size={14} /> Export CSV
                      </button>
                    </>
                  )}
                  <button
                    className="icon-button"
                    aria-label="Refresh run comparison"
                    onClick={() => void loadComparisonRuns(compareRunAId, compareRunBId)}
                  >
                    <RefreshCw size={15} />
                  </button>
                </div>
              )}
            </div>

            {runs.length < 2 ? (
              <EvalStateMessage
                state="empty"
                title="At least two saved runs required"
                message="Run at least two evaluations to compare historical accuracy, regressions, and improvements."
              />
            ) : (
              <>
                <div className="eval-compare-selectors">
                  <label className="synthetic-field">
                    <span>Baseline run (Run A)</span>
                    <select
                      value={compareRunAId}
                      onChange={(event) => setCompareRunAId(event.target.value)}
                    >
                      {runs.map((run) => (
                        <option key={`a-${run.run_id}`} value={run.run_id}>
                          {run.run_id.slice(0, 8)} · {new Date(run.created_at).toLocaleString()} ({run.model_ids.join(", ")})
                        </option>
                      ))}
                    </select>
                  </label>
                  <label className="synthetic-field">
                    <span>Comparison run (Run B)</span>
                    <select
                      value={compareRunBId}
                      onChange={(event) => setCompareRunBId(event.target.value)}
                    >
                      {runs.map((run) => (
                        <option key={`b-${run.run_id}`} value={run.run_id}>
                          {run.run_id.slice(0, 8)} · {new Date(run.created_at).toLocaleString()} ({run.model_ids.join(", ")})
                        </option>
                      ))}
                    </select>
                  </label>
                </div>

                {compareRunAId === compareRunBId && (
                  <p className="synthetic-review-error" role="alert">
                    Select two different saved run IDs to compare.
                  </p>
                )}

                {compareState === "loading" && (
                  <EvalStateMessage state="loading" title="Loading comparison" message="Fetching both saved evaluation runs…" />
                )}

                {compareState === "error" && (
                  <EvalStateMessage
                    state="error"
                    title="Comparison unavailable"
                    message={compareError}
                    onRetry={() => void loadComparisonRuns(compareRunAId, compareRunBId)}
                  />
                )}

                {compareState === "ready" && compareRunA && compareRunB && compareRunAId !== compareRunBId && (
                  <>
                    <div className="eval-block">
                      <div className="synthetic-section-title">
                        <strong>Model comparison (Run A vs Run B)</strong>
                        <span>
                          {compareRunA.run_id.slice(0, 8)} ({compareRunA.configuration.approved_reference_count}q) →{" "}
                          {compareRunB.run_id.slice(0, 8)} ({compareRunB.configuration.approved_reference_count}q)
                        </span>
                      </div>
                      <div className="eval-table-wrap">
                        <table className="eval-table">
                          <thead>
                            <tr>
                              <th>Model</th>
                              <th>Status (A → B)</th>
                              <th>Exact Match</th>
                              <th>Normalized Accuracy</th>
                              <th>Semantic Avg (Supp.)</th>
                              <th>C / P / I / Err (A → B)</th>
                            </tr>
                          </thead>
                          <tbody>
                            {compareModels.map(({ modelId, summaryA, summaryB }) => {
                              const exactOutcome = metricChange(
                                summaryA?.exact_accuracy ?? null,
                                summaryB?.exact_accuracy ?? null,
                              );
                              const normOutcome = metricChange(
                                summaryA?.normalized_accuracy ?? null,
                                summaryB?.normalized_accuracy ?? null,
                              );
                              const semA = summaryA?.semantic_average_score ?? null;
                              const semB = summaryB?.semantic_average_score ?? null;
                              const displayName = summaryB?.model_name ?? summaryA?.model_name ?? modelId;
                              const providerModel = summaryB?.provider_model ?? summaryA?.provider_model ?? "";
                              return (
                                <tr key={modelId}>
                                  <td>
                                    <strong>{displayName}</strong>
                                    <br />
                                    <small>{providerModel}</small>
                                  </td>
                                  <td>
                                    <small>
                                      {summaryA ? summaryA.status : "Not in run"} → {summaryB ? summaryB.status : "Not in run"}
                                    </small>
                                  </td>
                                  <td>
                                    <strong>
                                      {summaryA ? percent(summaryA.exact_accuracy) : "—"} →{" "}
                                      {summaryB ? percent(summaryB.exact_accuracy) : "—"}
                                    </strong>
                                    {summaryA && summaryB && (
                                      <div className="eval-delta-row">
                                        <span className={`status-pill ${changeBadgeClass(exactOutcome)}`}>
                                          {exactOutcome} ({formatSignedPercentDelta(summaryA.exact_accuracy, summaryB.exact_accuracy)})
                                        </span>
                                      </div>
                                    )}
                                  </td>
                                  <td>
                                    <strong>
                                      {summaryA ? percent(summaryA.normalized_accuracy) : "—"} →{" "}
                                      {summaryB ? percent(summaryB.normalized_accuracy) : "—"}
                                    </strong>
                                    {summaryA && summaryB && (
                                      <div className="eval-delta-row">
                                        <span className={`status-pill ${changeBadgeClass(normOutcome)}`}>
                                          {normOutcome} ({formatSignedPercentDelta(summaryA.normalized_accuracy, summaryB.normalized_accuracy)})
                                        </span>
                                      </div>
                                    )}
                                  </td>
                                  <td>
                                    {semA !== null ? semA.toFixed(1) : "—"} → {semB !== null ? semB.toFixed(1) : "—"}
                                  </td>
                                  <td>
                                    <small>
                                      {summaryA
                                        ? `${summaryA.correct_count}/${summaryA.partial_count}/${summaryA.incorrect_count}/${summaryA.error_count}`
                                        : "—"}{" "}
                                      →{" "}
                                      {summaryB
                                        ? `${summaryB.correct_count}/${summaryB.partial_count}/${summaryB.incorrect_count}/${summaryB.error_count}`
                                        : "—"}
                                    </small>
                                  </td>
                                </tr>
                              );
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="eval-block">
                      <div className="synthetic-section-title">
                        <strong>Per-category normalized accuracy</strong>
                        <span>{compareCategories.length} categories</span>
                      </div>
                      <div className="eval-table-wrap">
                        <table className="eval-table">
                          <thead>
                            <tr>
                              <th>Category</th>
                              <th>Model</th>
                              <th>Run A</th>
                              <th>Run B</th>
                              <th>Delta</th>
                            </tr>
                          </thead>
                          <tbody>
                            {compareCategories.flatMap((category) =>
                              compareModels.map(({ modelId, summaryA, summaryB }) => {
                                const catA = summaryA?.per_category.find((c) => c.category === category) ?? null;
                                const catB = summaryB?.per_category.find((c) => c.category === category) ?? null;
                                const outcome = metricChange(
                                  catA?.normalized_accuracy ?? null,
                                  catB?.normalized_accuracy ?? null,
                                );
                                return (
                                  <tr key={`${category}-${modelId}`}>
                                    <td>{category.replaceAll("_", " ")}</td>
                                    <td><strong>{modelId}</strong></td>
                                    <td>{catA ? `${percent(catA.normalized_accuracy)} (${catA.normalized_match_count}/${catA.total})` : "—"}</td>
                                    <td>{catB ? `${percent(catB.normalized_accuracy)} (${catB.normalized_match_count}/${catB.total})` : "—"}</td>
                                    <td>
                                      {catA && catB ? (
                                        <span className={`status-pill ${changeBadgeClass(outcome)}`}>
                                          {outcome} ({formatSignedPercentDelta(catA.normalized_accuracy, catB.normalized_accuracy)})
                                        </span>
                                      ) : (
                                        "—"
                                      )}
                                    </td>
                                  </tr>
                                );
                              }),
                            )}
                          </tbody>
                        </table>
                      </div>
                    </div>

                    <div className="eval-block">
                      <div className="synthetic-section-title">
                        <strong>Per-question answer differences</strong>
                        <div className="eval-filter-pills">
                          {(["ALL", "CHANGED", "IMPROVED", "REGRESSED", "UNCHANGED"] as CompareChangeFilter[]).map(
                            (filter) => (
                              <button
                                key={filter}
                                className={`synthetic-view-tab ${compareFilter === filter ? "is-active" : ""}`}
                                onClick={() => setCompareFilter(filter)}
                              >
                                {filter}
                              </button>
                            ),
                          )}
                        </div>
                      </div>
                      {filteredCompareQuestions.length === 0 ? (
                        <EvalStateMessage
                          state="empty"
                          title="No matching questions"
                          message="No questions match the selected change filter."
                        />
                      ) : (
                        <div className="eval-question-list">
                          {filteredCompareQuestions.map((item) => (
                            <article key={item.key} className="eval-question-card">
                              <div className="eval-question-header">
                                <span className="eyebrow">
                                  {item.ref.batch_id.slice(0, 14)} · {item.ref.scene_id} · {item.ref.category.replaceAll("_", " ")}
                                </span>
                                <strong>{item.ref.question}</strong>
                                <small>
                                  Approved ground truth: <code>{item.ref.reference_answer}</code>
                                </small>
                              </div>
                              <div className="eval-model-answers">
                                {item.modelDiffs.map(({ modelId, ansA, ansB, outcome }) => (
                                  <div key={modelId} className="eval-model-answer-row">
                                    <div className="eval-model-answer-top">
                                      <strong>{modelId}</strong>
                                      <span className={`status-pill ${changeBadgeClass(outcome)}`}>
                                        {outcome}
                                      </span>
                                    </div>
                                    <div className="eval-compare-qa-grid">
                                      <div>
                                        <small>Run A ({ansA ? ansA.verdict : "Not in run"})</small>
                                        <p>{ansA ? (ansA.predicted_answer ?? ansA.error_message ?? "No answer") : "—"}</p>
                                      </div>
                                      <div>
                                        <small>Run B ({ansB ? ansB.verdict : "Not in run"})</small>
                                        <p>{ansB ? (ansB.predicted_answer ?? ansB.error_message ?? "No answer") : "—"}</p>
                                      </div>
                                    </div>
                                  </div>
                                ))}
                              </div>
                            </article>
                          ))}
                        </div>
                      )}
                    </div>
                  </>
                )}
              </>
            )}
          </div>
        )}

        {activeTab === "run" && runDetailState === "loading" && (
          <EvalStateMessage state="loading" title="Loading run" message="Fetching evaluation metrics and analysis…" />
        )}
        {activeTab === "run" && runDetailState === "error" && (
          <EvalStateMessage state="error" title="Run unavailable" message={runDetailError} />
        )}
        {activeTab === "run" && runDetailState === "ready" && !activeRun && (
          <EvalStateMessage
            state="empty"
            title="Select or start an evaluation run"
            message="Choose models and approved Industrial Safety references on the left to evaluate multimodal accuracy."
          />
        )}
        {activeTab === "run" && runDetailState === "ready" && activeRun && (
          <div className="eval-results-body">
            <div className="panel-heading synthetic-main-heading">
              <div>
                <span className="eyebrow">RUN {activeRun.run_id}</span>
                <h2>{activeRun.dataset_family.replaceAll("_", " ")} Model Evaluation</h2>
                <p>
                  Evaluated {activeRun.configuration.approved_reference_count} human-approved references across{" "}
                  {activeRun.configuration.scene_count} scenes · Created{" "}
                  {new Date(activeRun.created_at).toLocaleString()}
                </p>
              </div>
              <div className="eval-header-actions">
                <span className="synthetic-scene-type">
                  Semantic judge: {activeRun.semantic_judging_status}
                </span>
                <button
                  type="button"
                  className="secondary-button eval-export-button"
                  onClick={handleExportActiveRunJson}
                >
                  <Download size={14} /> Export JSON
                </button>
                <button
                  type="button"
                  className="secondary-button eval-export-button"
                  onClick={handleExportActiveRunCsv}
                >
                  <Download size={14} /> Export CSV
                </button>
              </div>
            </div>

            <div className="eval-disclaimer">
              <ShieldAlert size={16} />
              <span>{activeRun.semantic_judging_note}</span>
            </div>

            <div className="eval-block">
              <div className="synthetic-section-title">
                <strong>Model comparison table</strong>
                <span>Exact match, normalized accuracy, and supplementary semantic score</span>
              </div>
              <div className="eval-table-wrap">
                <table className="eval-table">
                  <thead>
                    <tr>
                      <th>Model</th>
                      <th>Status</th>
                      <th>Exact Match</th>
                      <th>Normalized</th>
                      <th>Semantic Avg (Supp.)</th>
                      <th>Correct / Partial / Incorrect / Err</th>
                    </tr>
                  </thead>
                  <tbody>
                    {activeRun.model_summaries.map((summary) => (
                      <tr key={summary.model_id}>
                        <td>
                          <strong>{summary.model_name}</strong>
                          <br />
                          <small>{summary.provider_model}</small>
                        </td>
                        <td>
                          <span
                            className={`status-pill ${
                              summary.status === "completed"
                                ? "status-approved"
                                : summary.status === "partial"
                                  ? "status-pending"
                                  : "status-rejected"
                            }`}
                          >
                            {summary.status}
                          </span>
                        </td>
                        <td>
                          <strong>{percent(summary.exact_accuracy)}</strong>
                          <br />
                          <small>
                            {summary.exact_match_count}/{summary.total_questions}
                          </small>
                        </td>
                        <td>
                          <strong>{percent(summary.normalized_accuracy)}</strong>
                          <br />
                          <small>
                            {summary.normalized_match_count}/{summary.total_questions}
                          </small>
                        </td>
                        <td>
                          {summary.semantic_average_score !== null
                            ? `${summary.semantic_average_score.toFixed(1)} / 100`
                            : "—"}
                        </td>
                        <td>
                          {summary.correct_count} / {summary.partial_count} / {summary.incorrect_count} /{" "}
                          {summary.error_count}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>

            <div className="eval-charts-grid">
              <div className="eval-chart-card">
                <div className="synthetic-section-title">
                  <strong>
                    <BarChart3 size={14} /> Overall accuracy comparison
                  </strong>
                  <span>Exact vs Normalized</span>
                </div>
                <div className="eval-bars">
                  {activeRun.model_summaries.map((summary) => (
                    <div key={summary.model_id} className="eval-bar-group">
                      <span className="eval-bar-label">{summary.model_id}</span>
                      <div className="eval-bar-row">
                        <small>Exact</small>
                        <div className="eval-bar-track">
                          <div
                            className="eval-bar-fill is-exact"
                            style={{ width: `${Math.round(summary.exact_accuracy * 100)}%` }}
                          />
                        </div>
                        <span>{percent(summary.exact_accuracy)}</span>
                      </div>
                      <div className="eval-bar-row">
                        <small>Normalized</small>
                        <div className="eval-bar-track">
                          <div
                            className="eval-bar-fill is-normalized"
                            style={{ width: `${Math.round(summary.normalized_accuracy * 100)}%` }}
                          />
                        </div>
                        <span>{percent(summary.normalized_accuracy)}</span>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="eval-chart-card">
                <div className="synthetic-section-title">
                  <strong>Per-category normalized accuracy</strong>
                  <span>{allCategories.length} categories</span>
                </div>
                <div className="eval-bars">
                  {allCategories.map((category) => (
                    <div key={category} className="eval-bar-group">
                      <span className="eval-bar-label">{category.replaceAll("_", " ")}</span>
                      {activeRun.model_summaries.map((summary) => {
                        const cat = summary.per_category.find((c) => c.category === category);
                        const acc = cat ? cat.normalized_accuracy : 0;
                        return (
                          <div key={summary.model_id} className="eval-bar-row">
                            <small>{summary.model_id}</small>
                            <div className="eval-bar-track">
                              <div
                                className="eval-bar-fill is-normalized"
                                style={{ width: `${Math.round(acc * 100)}%` }}
                              />
                            </div>
                            <span>{percent(acc)}</span>
                          </div>
                        );
                      })}
                    </div>
                  ))}
                </div>
              </div>
            </div>

            <div className="eval-block">
              <div className="synthetic-section-title">
                <strong>Per-question comparison &amp; error analysis</strong>
                <div className="eval-filter-pills">
                  {(["ALL", "INCORRECT", "PARTIAL", "ERROR", "CORRECT"] as VerdictFilter[]).map(
                    (filter) => (
                      <button
                        key={filter}
                        className={`synthetic-view-tab ${verdictFilter === filter ? "is-active" : ""}`}
                        onClick={() => setVerdictFilter(filter)}
                      >
                        {filter}
                      </button>
                    ),
                  )}
                </div>
              </div>

              <div className="eval-question-list">
                {filteredQuestions.map((item) => (
                  <article key={`${item.batch_id}/${item.scene_id}/${item.question_id}`} className="eval-question-card">
                    <div className="eval-question-header">
                      <span className="eyebrow">
                        {item.scene_id} · {item.category.replaceAll("_", " ")}
                      </span>
                      <strong>{item.question}</strong>
                      <small>
                        Approved ground truth: <code>{item.reference_answer}</code>
                      </small>
                    </div>
                    <div className="eval-model-answers">
                      {activeRun.model_summaries.map((summary) => {
                        const ans = item.model_results[summary.model_id];
                        if (!ans) return null;
                        return (
                          <div key={summary.model_id} className="eval-model-answer-row">
                            <div className="eval-model-answer-top">
                              <strong>{summary.model_id}</strong>
                              <span
                                className={`status-pill ${
                                  ans.verdict === "CORRECT"
                                    ? "status-approved"
                                    : ans.verdict === "PARTIAL"
                                      ? "status-pending"
                                      : "status-rejected"
                                }`}
                              >
                                {ans.verdict === "CORRECT" && <CheckCircle2 size={12} />}
                                {ans.verdict === "ERROR" && <XCircle size={12} />}
                                {ans.verdict}
                              </span>
                            </div>
                            <p>
                              {ans.predicted_answer !== null
                                ? ans.predicted_answer
                                : ans.error_message || "No answer returned."}
                            </p>
                            {ans.semantic_explanation && (
                              <small>
                                Supplementary semantic ({ans.semantic_score}/100): {ans.semantic_explanation}
                              </small>
                            )}
                          </div>
                        );
                      })}
                    </div>
                  </article>
                ))}
              </div>
            </div>
          </div>
        )}
      </section>
    </div>
  );
}
