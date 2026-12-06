import { useEffect, useMemo, useState } from "react";
import {
  Activity,
  AlertCircle,
  ArrowDownRight,
  ArrowRight,
  BarChart3,
  Check,
  CheckCircle2,
  ChevronRight,
  Clock3,
  Database,
  FileImage,
  GitCompareArrows,
  History,
  LayoutDashboard,
  LoaderCircle,
  LogOut,
  Menu,
  Plus,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Trophy,
  Upload,
  Users,
  Wifi,
  X,
  Zap,
} from "lucide-react";
import SyntheticReferenceReview from "./SyntheticReferenceReview";
import ModelEvaluation from "./ModelEvaluation";
import { AuthScreen, UserManagementModal } from "./AuthGate";
import {
  API_BASE_URL,
  approveProposedReferences,
  autoAnalyzeImage,
  evaluateBenchmarkSemantics,
  evaluateDatasetRecord,
  evaluateProvisionalModels,
  getAuthStatus,
  getBenchmarkComparison,
  getBenchmarkReport,
  getDataset,
  getDatasetImageUrl,
  getEvaluations,
  getOllamaModelStatus,
  logoutUser,
  saveDatasetRecord,
  setStoredAuthToken,
  updateReferenceAnswers,
  verifyReferenceAnswers,
} from "./api";
import type {
  AuthUser,
  AutoAnalyzeResult,
  BenchmarkComparisonResponse,
  BenchmarkReport,
  BenchmarkSemanticEvaluationResponse,
  DatasetRecord,
  EvaluationResult,
  OllamaModelStatusResponse,
  ProvisionalModelId,
  ProvisionalModelResult,
} from "./types";

type Page = "Dashboard" | "Image Dataset" | "Synthetic Review" | "Model Evaluation" | "Benchmark Results" | "Model Comparison" | "Evaluation History";
type LoadState = "loading" | "ready" | "error";
type UploadWorkflowState = "idle" | "analyzing" | "saving" | "evaluating" | "complete" | "partial" | "error";
type UploadFailureStage = "analysis" | "saving" | "evaluation";
type EvaluationStatusFilter = "all" | "evaluated" | "not-evaluated";
type ReferenceStatusFilter = "all" | "unverified" | "verified";
type DashboardActivity = {
  id: string;
  title: string;
  filename: string;
  timestamp: string;
  timestampValue: number;
  status: string;
  statusClass: "activity-status-saved" | "activity-status-completed" | "activity-status-provisional";
  detail: string;
};

const MAX_IMAGE_SIZE_BYTES = 10 * 1024 * 1024;
const SUPPORTED_IMAGE_TYPES: Record<string, string[]> = {
  ".jpg": ["image/jpeg", "image/jpg"],
  ".jpeg": ["image/jpeg", "image/jpg"],
  ".png": ["image/png"],
  ".webp": ["image/webp"],
};

const navigation: Array<{ label: Page; icon: typeof LayoutDashboard }> = [
  { label: "Dashboard", icon: LayoutDashboard },
  { label: "Image Dataset", icon: Database },
  { label: "Synthetic Review", icon: ShieldCheck },
  { label: "Model Evaluation", icon: BarChart3 },
  { label: "Benchmark Results", icon: Trophy },
  { label: "Model Comparison", icon: GitCompareArrows },
  { label: "Evaluation History", icon: History },
];

function formatDate(value: string) {
  return new Date(value).toLocaleDateString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
  });
}

function formatTimestamp(value: string) {
  return new Date(value).toLocaleString(undefined, {
    month: "short",
    day: "numeric",
    year: "numeric",
    hour: "numeric",
    minute: "2-digit",
  });
}

function buildDashboardActivities(
  records: DatasetRecord[],
  evaluations: EvaluationResult[],
): DashboardActivity[] {
  const filenames = new Map(
    records.map((record) => [
      record.image_id,
      safeText(record.image_filename).trim() || "Filename unavailable",
    ]),
  );
  const activities: DashboardActivity[] = [];

  for (const record of records) {
    const timestampValue = Date.parse(record.created_at);
    if (!Number.isFinite(timestampValue)) continue;
    activities.push({
      id: `dataset-${record.image_id}`,
      title: "Dataset record saved",
      filename: filenames.get(record.image_id) ?? "Filename unavailable",
      timestamp: record.created_at,
      timestampValue,
      status: "Saved",
      statusClass: "activity-status-saved",
      detail: "",
    });
  }

  for (const evaluation of evaluations) {
    const filename = filenames.get(evaluation.image_id);
    const timestampValue = Date.parse(evaluation.evaluated_at);
    if (!filename || !Number.isFinite(timestampValue)) continue;
    const isProvisional = evaluation.is_provisional === true
      || evaluation.reference_source === "ai_proposed";
    activities.push({
      id: `evaluation-${evaluation.evaluation_id}`,
      title: isProvisional ? "Provisional evaluation completed" : "Evaluation completed",
      filename,
      timestamp: evaluation.evaluated_at,
      timestampValue,
      status: isProvisional ? "Completed · provisional" : "Completed",
      statusClass: isProvisional ? "activity-status-provisional" : "activity-status-completed",
      detail: safeText(evaluation.evaluated_model_name),
    });
  }

  return activities
    .sort((left, right) => right.timestampValue - left.timestampValue)
    .slice(0, 8);
}

function getErrorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
}

function safeText(value: unknown) {
  return typeof value === "string" ? value : "";
}

function DatasetThumbnail({
  record,
  onPreview,
}: {
  record: DatasetRecord;
  onPreview: (record: DatasetRecord) => void;
}) {
  const [imageUnavailable, setImageUnavailable] = useState(false);
  const filename = safeText(record.image_filename).trim() || "Untitled image";

  return (
    <button
      type="button"
      className="record-thumb-button"
      aria-label={`Preview ${filename}`}
      onClick={(event) => {
        event.stopPropagation();
        onPreview(record);
      }}
    >
      {imageUnavailable ? (
        <span className="record-thumb-fallback"><FileImage size={19} /></span>
      ) : (
        <img
          src={getDatasetImageUrl(record.image_id)}
          alt=""
          loading="lazy"
          decoding="async"
          onError={() => setImageUnavailable(true)}
        />
      )}
    </button>
  );
}

function ImageLightbox({
  record,
  onClose,
}: {
  record: DatasetRecord;
  onClose: () => void;
}) {
  const [imageUnavailable, setImageUnavailable] = useState(false);
  const filename = safeText(record.image_filename).trim() || "Untitled image";

  useEffect(() => {
    const closeOnEscape = (event: KeyboardEvent) => {
      if (event.key === "Escape") onClose();
    };
    window.addEventListener("keydown", closeOnEscape);
    return () => window.removeEventListener("keydown", closeOnEscape);
  }, [onClose]);

  return (
    <div className="image-lightbox-backdrop" onClick={onClose} role="presentation">
      <section
        className="image-lightbox"
        role="dialog"
        aria-modal="true"
        aria-labelledby="image-lightbox-title"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="image-lightbox-heading">
          <div>
            <span className="eyebrow">SAVED IMAGE PREVIEW</span>
            <h2 id="image-lightbox-title">{filename}</h2>
          </div>
          <button type="button" className="icon-button" aria-label="Close image preview" onClick={onClose}>
            <X size={17} />
          </button>
        </div>
        <div className="image-lightbox-content">
          {imageUnavailable ? (
            <div className="image-lightbox-fallback">
              <FileImage size={30} />
              <p>Saved image preview is unavailable.</p>
            </div>
          ) : (
            <img
              src={getDatasetImageUrl(record.image_id)}
              alt={filename}
              onError={() => setImageUnavailable(true)}
            />
          )}
        </div>
      </section>
    </div>
  );
}

function EvaluationQuestionDetails({ evaluation }: { evaluation: EvaluationResult }) {
  const questions = Array.isArray(evaluation.question_results)
    ? evaluation.question_results
    : [];

  return (
    <details className="benchmark-question-details">
      <summary>
        <span>Per-question details</span>
        <small>{questions.length} questions</small>
      </summary>
      {questions.length === 0 ? (
        <p className="benchmark-no-question-details">No per-question results were persisted.</p>
      ) : (
        <div className="benchmark-question-list">
          {questions.map((question, index) => {
            const explanation = safeText(question.explanation).trim();
            const isCorrect = question.correctness_label === "correct";

            return (
              <details className="benchmark-question-card" key={`${question.category}-${index}`}>
                <summary>
                  <span className="benchmark-question-prompt">
                    <small>{question.category}</small>
                    <strong>{safeText(question.question).trim() || "Question text unavailable"}</strong>
                  </span>
                  <span className={`question-outcome ${isCorrect ? "question-outcome-correct" : "question-outcome-incorrect"}`}>
                    {isCorrect ? "Correct" : "Incorrect"} · {question.score}/100
                  </span>
                </summary>
                <div className="benchmark-question-content">
                  <div>
                    <span>AI / model answer</span>
                    <p>{safeText(question.ai_answer).trim() || "No model answer was persisted."}</p>
                  </div>
                  <div>
                    <span>Reference answer</span>
                    <p>{safeText(question.reference_answer).trim() || "No reference answer was persisted."}</p>
                  </div>
                  {explanation && (
                    <div className="benchmark-question-explanation">
                      <span>Reason</span>
                      <p>{explanation}</p>
                    </div>
                  )}
                </div>
              </details>
            );
          })}
        </div>
      )}
    </details>
  );
}

function validateImageFile(file: File) {
  const extension = file.name.slice(file.name.lastIndexOf(".")).toLowerCase();
  const allowedMimeTypes = SUPPORTED_IMAGE_TYPES[extension];
  if (!allowedMimeTypes || (file.type && !allowedMimeTypes.includes(file.type.toLowerCase()))) {
    return "Choose a JPG, JPEG, PNG, or WEBP image.";
  }
  if (file.size === 0) {
    return "The selected image is empty.";
  }
  if (file.size > MAX_IMAGE_SIZE_BYTES) {
    return "The image must be 10 MiB or smaller.";
  }
  return "";
}

function formatFileSize(bytes: number) {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
}

function isProposalApproved(question: DatasetRecord["questions"][number]) {
  const proposal = safeText(question.proposed_reference_answer).trim();
  return proposal !== ""
    && question.verification_status === "verified"
    && safeText(question.reference_answer) === proposal;
}

function StateMessage({
  icon,
  title,
  message,
  action,
}: {
  icon: "loading" | "error" | "empty";
  title: string;
  message: string;
  action?: React.ReactNode;
}) {
  const StateIcon = icon === "loading" ? LoaderCircle : icon === "error" ? AlertCircle : Database;
  return (
    <div className={`state-message state-${icon}`}>
      <span className="state-icon">
        <StateIcon size={20} className={icon === "loading" ? "spin" : ""} />
      </span>
      <div>
        <strong>{title}</strong>
        <p>{message}</p>
        {action}
      </div>
    </div>
  );
}

function StrictComparisonPanel({
  report,
  state,
  error,
  onRetry,
}: {
  report: BenchmarkComparisonResponse | null;
  state: LoadState;
  error: string;
  onRetry: () => void;
}) {
  return (
    <article className="panel strict-comparison-panel">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">STRICT NORMALIZED EXACT-MATCH</span>
          <h2>Saved question comparison</h2>
        </div>
        <button className="text-button" disabled={state === "loading"} onClick={onRetry}>
          {state === "loading" ? <LoaderCircle size={14} className="spin" /> : <RefreshCw size={14} />}
          Refresh
        </button>
      </div>
      <p className="strict-comparison-note">
        {report?.exact_match_description
          ?? "Complete answers must match after normalization; this is not semantic scoring."}
        {" "}This comparison does not claim model improvement.
      </p>
      {state === "loading" && (
        <StateMessage
          icon="loading"
          title="Loading saved comparison"
          message="Fetching question-level predictions and exact-match results…"
        />
      )}
      {state === "error" && (
        <StateMessage
          icon="error"
          title="Comparison unavailable"
          message={error}
          action={<button className="text-button" onClick={onRetry}><RefreshCw size={14} /> Retry</button>}
        />
      )}
      {state === "ready" && !report && (
        <StateMessage
          icon="empty"
          title="No comparison data"
          message="There are no saved question-level comparison results."
        />
      )}
      {state === "ready" && report && (
        <>
          <div className="strict-comparison-summary">
            <div>
              <span>Total questions</span>
              <strong>{report.total_questions}</strong>
            </div>
            <div>
              <span>Base Qwen exact matches</span>
              <strong>{report.base_exact_matches} / {report.total_questions}</strong>
            </div>
            <div>
              <span>VisionLoop LoRA exact matches</span>
              <strong>{report.lora_exact_matches} / {report.total_questions}</strong>
            </div>
          </div>
          <div className="strict-comparison-list">
            {report.comparisons.map((comparison, index) => (
              <article
                className="strict-comparison-card"
                key={`${index}-${comparison.question}`}
              >
                <div className="strict-comparison-question">
                  <span>Question {index + 1}</span>
                  <h3>{comparison.question}</h3>
                </div>
                <div className="strict-reference-answer">
                  <span>Reference answer</span>
                  <p>{comparison.reference_answer}</p>
                </div>
                <div className="strict-model-grid">
                  {[
                    {
                      name: "Base Qwen",
                      prediction: comparison.base_prediction,
                      isMatch: comparison.base_exact_match,
                      style: "base",
                    },
                    {
                      name: "VisionLoop LoRA",
                      prediction: comparison.lora_prediction,
                      isMatch: comparison.lora_exact_match,
                      style: "lora",
                    },
                  ].map((model) => (
                    <div className={`strict-model-answer strict-model-${model.style}`} key={model.name}>
                      <div className="strict-model-heading">
                        <strong>{model.name}</strong>
                        <span className={`question-outcome ${model.isMatch ? "question-outcome-correct" : "question-outcome-incorrect"}`}>
                          {model.isMatch ? <><Check size={11} /> Exact match</> : <><X size={11} /> Mismatch</>}
                        </span>
                      </div>
                      <p>{model.prediction}</p>
                    </div>
                  ))}
                </div>
              </article>
            ))}
          </div>
        </>
      )}
    </article>
  );
}

function SemanticEvaluationPanel({
  report,
  state,
  error,
  onRetry,
}: {
  report: BenchmarkSemanticEvaluationResponse | null;
  state: LoadState;
  error: string;
  onRetry: () => void;
}) {
  return (
    <article className="panel semantic-evaluation-panel">
      <div className="panel-heading">
        <div>
          <span className="eyebrow">LOCAL LLM-AS-JUDGE · NOT VERIFIED GROUND TRUTH</span>
          <h2>Semantic evaluation</h2>
        </div>
        <button className="text-button" disabled={state === "loading"} onClick={onRetry}>
          {state === "loading" ? <LoaderCircle size={14} className="spin" /> : <RefreshCw size={14} />}
          {state === "error" ? "Retry" : "Run again"}
        </button>
      </div>
      <p className="semantic-evaluation-note">
        {report?.method_description
          ?? "Uses local Ollama Qwen to compare each prediction with the question and supplied reference. This does not verify ground truth."}
      </p>
      {state === "loading" && (
        <StateMessage
          icon="loading"
          title="Running local semantic evaluation"
          message="Waiting for the configured Ollama Qwen judge…"
        />
      )}
      {state === "error" && (
        <StateMessage
          icon="error"
          title="Local semantic evaluation unavailable"
          message={error}
          action={<button className="text-button" onClick={onRetry}><RefreshCw size={14} /> Retry evaluation</button>}
        />
      )}
      {state === "ready" && !report && (
        <StateMessage
          icon="empty"
          title="No semantic results"
          message="The local evaluator did not return semantic results."
        />
      )}
      {state === "ready" && report && (
        <>
          <div className="semantic-evaluator-meta">
            <span>Evaluator: <strong>{report.evaluator_model}</strong></span>
            <span>Score bands: {report.score_classification}</span>
            <span>Questionable references: {report.questionable_reference_count} / {report.total_questions}</span>
          </div>
          <div className="semantic-summary-grid">
            {[
              { name: "Base Qwen", summary: report.base_qwen },
              { name: "VisionLoop LoRA", summary: report.lora_qwen },
            ].map(({ name, summary }) => (
              <section className="semantic-model-summary" key={name}>
                <div className="semantic-summary-heading">
                  <h3>{name}</h3>
                  <span>{summary.scored_question_count} scored · {summary.excluded_question_count} excluded</span>
                </div>
                <div className="semantic-class-counts">
                  <div className="semantic-count-correct"><span>Correct</span><strong>{summary.correct_count}</strong></div>
                  <div className="semantic-count-partial"><span>Partial</span><strong>{summary.partial_count}</strong></div>
                  <div className="semantic-count-incorrect"><span>Incorrect</span><strong>{summary.incorrect_count}</strong></div>
                </div>
              </section>
            ))}
          </div>
          <p className="semantic-counts-note">
            Aggregate counts include only references the local judge marked usable for comparison. That label does not mean a reference is verified.
          </p>
          <div className="semantic-question-list">
            {report.questions.map((question, index) => (
              <article className="semantic-question-card" key={`${index}-${question.question}`}>
                <div className="semantic-question-heading">
                  <span>Question {index + 1}</span>
                  <h3>{question.question}</h3>
                </div>
                <div className={`semantic-reference ${question.reference_status === "questionable" ? "semantic-reference-questionable" : ""}`}>
                  <div className="semantic-reference-heading">
                    <strong>Provided reference</strong>
                    <span className={`semantic-reference-status ${question.reference_status === "questionable" ? "status-questionable" : "status-usable"}`}>
                      {question.reference_status === "questionable"
                        ? "Questionable · excluded from counts"
                        : "Usable for comparison · not verified"}
                    </span>
                  </div>
                  <p>{question.reference_answer}</p>
                  <small>{question.reference_explanation}</small>
                </div>
                <div className="semantic-answer-grid">
                  {[
                    {
                      name: "Base Qwen",
                      prediction: question.base_prediction,
                      evaluation: question.base_semantic,
                    },
                    {
                      name: "VisionLoop LoRA",
                      prediction: question.lora_prediction,
                      evaluation: question.lora_semantic,
                    },
                  ].map(({ name, prediction, evaluation }) => (
                    <div className="semantic-answer-card" key={name}>
                      <div className="semantic-answer-heading">
                        <strong>{name}</strong>
                        <span className={`semantic-classification semantic-classification-${evaluation.classification.toLowerCase()}`}>
                          {evaluation.classification}
                        </span>
                      </div>
                      <span className="semantic-score">Semantic score: {evaluation.semantic_score} / 100</span>
                      <p className="semantic-prediction">{prediction}</p>
                      <p className="semantic-explanation">{evaluation.explanation}</p>
                    </div>
                  ))}
                </div>
              </article>
            ))}
          </div>
        </>
      )}
    </article>
  );
}

function MetricCard({
  label,
  value,
  suffix,
  detail,
  icon: Icon,
  accent = "cyan",
}: {
  label: string;
  value: string;
  suffix?: string;
  detail: string;
  icon: typeof Activity;
  accent?: "cyan" | "violet" | "blue" | "green" | "amber";
}) {
  return (
    <article className={`metric-card accent-${accent}`}>
      <div className="metric-top">
        <span className="metric-icon"><Icon size={18} /></span>
        <span className="metric-detail">{detail}</span>
      </div>
      <div className="metric-value">{value}<small>{suffix}</small></div>
      <div className="metric-label">{label}</div>
    </article>
  );
}

function ComparisonRow({
  label,
  base,
  lora,
  loraAvailable = true,
  suffix = "%",
  max = 100,
}: {
  label: string;
  base: number;
  lora: number;
  loraAvailable?: boolean;
  suffix?: string;
  max?: number;
}) {
  return (
    <div className="comparison-row">
      <div className="comparison-title">
        <span>{label}</span>
        <span className="comparison-numbers">
          <b>{base.toFixed(1)}{suffix}</b>
          <b>{loraAvailable ? `${lora.toFixed(1)}${suffix}` : "Unavailable"}</b>
        </span>
      </div>
      <div className="dual-bars">
        <span className="bar-track"><span className="bar-fill base-fill" style={{ width: `${Math.min((base / max) * 100, 100)}%` }} /></span>
        {loraAvailable
          ? <span className="bar-track"><span className="bar-fill lora-fill" style={{ width: `${Math.min((lora / max) * 100, 100)}%` }} /></span>
          : <span className="comparison-unavailable-track">Paused</span>}
      </div>
    </div>
  );
}

function BenchmarkNotice({ count }: { count: number }) {
  return (
    <div className="benchmark-notice">
      <span className="notice-icon"><ShieldCheck size={19} /></span>
      <div>
        <strong>Small-sample benchmark · {count} images</strong>
        <p>
          This benchmark uses only {count} images. It does not prove generalization or
          model improvement; treat these results as an initial comparison only.
        </p>
      </div>
    </div>
  );
}

function App() {
  const [page, setPage] = useState<Page>("Dashboard");
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);
  const [report, setReport] = useState<BenchmarkReport | null>(null);
  const [reportState, setReportState] = useState<LoadState>("loading");
  const [reportError, setReportError] = useState("");
  const [comparisonReport, setComparisonReport] = useState<BenchmarkComparisonResponse | null>(null);
  const [comparisonState, setComparisonState] = useState<LoadState>("loading");
  const [comparisonError, setComparisonError] = useState("");
  const [semanticReport, setSemanticReport] = useState<BenchmarkSemanticEvaluationResponse | null>(null);
  const [semanticState, setSemanticState] = useState<LoadState>("loading");
  const [semanticError, setSemanticError] = useState("");
  const [records, setRecords] = useState<DatasetRecord[]>([]);
  const [datasetState, setDatasetState] = useState<LoadState>("loading");
  const [datasetError, setDatasetError] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [answerDrafts, setAnswerDrafts] = useState<Record<string, string>>({});
  const [evaluations, setEvaluations] = useState<EvaluationResult[]>([]);
  const [historyState, setHistoryState] = useState<LoadState>("loading");
  const [historyError, setHistoryError] = useState("");
  const [historySearchText, setHistorySearchText] = useState("");
  const [historySelectedImageId, setHistorySelectedImageId] = useState("");
  const [ollamaModelStatus, setOllamaModelStatus] = useState<OllamaModelStatusResponse | null>(null);
  const [ollamaStatusState, setOllamaStatusState] = useState<LoadState>("loading");
  const [ollamaStatusError, setOllamaStatusError] = useState("");
  const [searchText, setSearchText] = useState("");
  const [evaluationStatusFilter, setEvaluationStatusFilter] = useState<EvaluationStatusFilter>("all");
  const [referenceStatusFilter, setReferenceStatusFilter] = useState<ReferenceStatusFilter>("all");
  const [previewRecord, setPreviewRecord] = useState<DatasetRecord | null>(null);
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [imagePreviewUrl, setImagePreviewUrl] = useState("");
  const [selectionError, setSelectionError] = useState("");
  const [analysis, setAnalysis] = useState<AutoAnalyzeResult | null>(null);
  const [uploadKey, setUploadKey] = useState("");
  const [uploadStatus, setUploadStatus] = useState<UploadWorkflowState>("idle");
  const [uploadError, setUploadError] = useState("");
  const [uploadFailedStage, setUploadFailedStage] = useState<UploadFailureStage | null>(null);
  const [workflowImageId, setWorkflowImageId] = useState("");
  const [provisionalModels, setProvisionalModels] = useState<ProvisionalModelResult[]>([]);
  const [busyAction, setBusyAction] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [actionError, setActionError] = useState("");
  const [authChecking, setAuthChecking] = useState(true);
  const [setupRequired, setSetupRequired] = useState(false);
  const [authUser, setAuthUser] = useState<AuthUser | null>(null);
  const [authError, setAuthError] = useState("");
  const [userModalOpen, setUserModalOpen] = useState(false);

  const selectedRecord = records.find((record) => record.image_id === selectedId) ?? null;
  const pendingProposalCategories = selectedRecord?.questions
    .filter((question) => safeText(question.proposed_reference_answer).trim() !== "" && !isProposalApproved(question))
    .map((question) => question.category) ?? [];
  const connectionIssue = reportState === "error" || datasetState === "error";
  const filteredRecords = useMemo(() => {
    const normalizedSearch = searchText.trim().toLowerCase();
    const evaluatedImageIds = new Set(evaluations.map((evaluation) => evaluation.image_id));

    return records.filter((record) => {
      const filename = safeText(record.image_filename).toLowerCase();
      if (normalizedSearch && !filename.includes(normalizedSearch)) return false;

      const allReferencesVerified =
        record.questions.length > 0
        && record.questions.every((question) => question.verification_status === "verified");
      const hasUnverifiedReferences = record.questions.some(
        (question) =>
          question.verification_status === "pending"
          && safeText(question.proposed_reference_answer).trim() !== "",
      );
      if (referenceStatusFilter === "verified" && !allReferencesVerified) return false;
      if (referenceStatusFilter === "unverified" && !hasUnverifiedReferences) return false;

      if (historyState === "ready" && evaluationStatusFilter !== "all") {
        const hasSavedEvaluation = evaluatedImageIds.has(record.image_id);
        if (evaluationStatusFilter === "evaluated" && !hasSavedEvaluation) return false;
        if (evaluationStatusFilter === "not-evaluated" && hasSavedEvaluation) return false;
      }
      return true;
    });
  }, [
    records,
    evaluations,
    searchText,
    evaluationStatusFilter,
    referenceStatusFilter,
    historyState,
  ]);
  const historyImageRecords = useMemo(() => {
    const latestEvaluationAt = new Map<string, number>();
    for (const evaluation of evaluations) {
      const evaluatedAt = Date.parse(evaluation.evaluated_at);
      if (!Number.isFinite(evaluatedAt)) continue;
      latestEvaluationAt.set(
        evaluation.image_id,
        Math.max(latestEvaluationAt.get(evaluation.image_id) ?? 0, evaluatedAt),
      );
    }

    return records
      .filter((record) => latestEvaluationAt.has(record.image_id))
      .sort((left, right) =>
        (latestEvaluationAt.get(right.image_id) ?? 0)
        - (latestEvaluationAt.get(left.image_id) ?? 0),
      );
  }, [records, evaluations]);
  const filteredHistoryImageRecords = useMemo(() => {
    const normalizedSearch = historySearchText.trim().toLowerCase();
    return historyImageRecords.filter((record) =>
      safeText(record.image_filename).toLowerCase().includes(normalizedSearch),
    );
  }, [historyImageRecords, historySearchText]);
  const selectedHistoryRecord =
    filteredHistoryImageRecords.find((record) => record.image_id === historySelectedImageId)
    ?? filteredHistoryImageRecords[0]
    ?? null;
  const selectedHistoryEvaluations = useMemo(() => {
    if (!selectedHistoryRecord) return [];
    return evaluations
      .filter((evaluation) => evaluation.image_id === selectedHistoryRecord.image_id)
      .sort((left, right) =>
        Date.parse(right.evaluated_at) - Date.parse(left.evaluated_at),
      );
  }, [evaluations, selectedHistoryRecord]);

  useEffect(() => {
    if (!imageFile) return;
    const previewUrl = URL.createObjectURL(imageFile);
    setImagePreviewUrl(previewUrl);
    return () => URL.revokeObjectURL(previewUrl);
  }, [imageFile]);

  async function loadReport() {
    setReportState("loading");
    setReportError("");
    try {
      setReport(await getBenchmarkReport());
      setReportState("ready");
    } catch (error) {
      setReportError(getErrorMessage(error));
      setReportState("error");
    }
  }

  async function loadComparison() {
    setComparisonState("loading");
    setComparisonError("");
    try {
      setComparisonReport(await getBenchmarkComparison());
      setComparisonState("ready");
    } catch (error) {
      setComparisonError(getErrorMessage(error));
      setComparisonState("error");
    }
  }

  async function loadSemanticEvaluation() {
    setSemanticState("loading");
    setSemanticError("");
    try {
      setSemanticReport(await evaluateBenchmarkSemantics());
      setSemanticState("ready");
    } catch (error) {
      setSemanticError(getErrorMessage(error));
      setSemanticState("error");
    }
  }

  async function loadDataset() {
    setDatasetState("loading");
    setDatasetError("");
    try {
      const dataset = await getDataset();
      setRecords(dataset);
      setSelectedId((previous) => previous || dataset[0]?.image_id || "");
      setDatasetState("ready");
    } catch (error) {
      setDatasetError(getErrorMessage(error));
      setDatasetState("error");
    }
  }

  async function loadOllamaModelStatus() {
    setOllamaStatusState("loading");
    setOllamaStatusError("");
    try {
      setOllamaModelStatus(await getOllamaModelStatus());
      setOllamaStatusState("ready");
    } catch (error) {
      setOllamaStatusError(getErrorMessage(error));
      setOllamaStatusState("error");
    }
  }

  async function restoreAuthSession() {
    setAuthChecking(true);
    setAuthError("");
    try {
      const status = await getAuthStatus();
      setSetupRequired(status.setup_required);
      if (status.authenticated && status.user) {
        setAuthUser(status.user);
      } else {
        setStoredAuthToken(null);
        setAuthUser(null);
      }
    } catch (err) {
      setAuthError(err instanceof Error ? err.message : "Could not check authentication status.");
    } finally {
      setAuthChecking(false);
    }
  }

  async function handleLogout() {
    try {
      await logoutUser();
    } catch {
      // Clear local session even if server session already expired.
    }
    setStoredAuthToken(null);
    setAuthUser(null);
    setUserModalOpen(false);
  }

  useEffect(() => {
    void restoreAuthSession();
  }, []);

  useEffect(() => {
    if (!authUser) return;
    void loadReport();
    void loadDataset();
  }, [authUser?.user_id]);

  useEffect(() => {
    if (page === "Model Comparison") {
      void loadOllamaModelStatus();
      if (comparisonState !== "ready") {
        void loadComparison();
      }
      if (semanticState !== "ready") {
        void loadSemanticEvaluation();
      }
    }
  }, [page]);

  useEffect(() => {
    if (
      (page !== "Dashboard"
        && page !== "Image Dataset"
        && page !== "Benchmark Results"
        && page !== "Evaluation History"
        && page !== "Model Comparison")
      || datasetState !== "ready"
    ) return;
    let active = true;
    setHistoryState("loading");
    setHistoryError("");
    const fetchHistory = async () => {
      try {
        const results = await Promise.all(
          records.map(async (record) => {
            try {
              return await getEvaluations(record.image_id);
            } catch (error) {
              if (error instanceof Error && "status" in error && error.status === 404) return [];
              throw error;
            }
          }),
        );
        if (active) {
          setEvaluations(results.flat().sort(
            (left, right) => new Date(right.evaluated_at).getTime() - new Date(left.evaluated_at).getTime(),
          ));
          setHistoryState("ready");
        }
      } catch (error) {
        if (active) {
          setHistoryError(getErrorMessage(error));
          setHistoryState("error");
        }
      }
    };
    void fetchHistory();
    return () => { active = false; };
  }, [page, datasetState, records]);

  useEffect(() => {
    if (!selectedRecord) return;
    setAnswerDrafts(Object.fromEntries(
      selectedRecord.questions.map((question) => [
        question.category,
        safeText(question.reference_answer),
      ]),
    ));
  }, [selectedId]);

  function navigate(nextPage: Page) {
    setPage(nextPage);
    setMobileMenuOpen(false);
    setActionMessage("");
    setActionError("");
  }

  async function runAction(name: string, operation: () => Promise<void>) {
    setBusyAction(name);
    setActionError("");
    setActionMessage("");
    try {
      await operation();
    } catch (error) {
      setActionError(getErrorMessage(error));
    } finally {
      setBusyAction("");
    }
  }

  async function runProvisionalEvaluation(
    imageId: string,
    models: ProvisionalModelId[] = ["base_qwen", "lora_qwen"],
  ) {
    const response = await evaluateProvisionalModels(imageId, models);
    const updatedModelIds = new Set(response.models.map((model) => model.model_id));
    const mergedModels = models.length === 2
      ? response.models
      : [
        ...provisionalModels.filter((model) => !updatedModelIds.has(model.model_id)),
        ...response.models,
      ];
    setProvisionalModels(mergedModels);
    setEvaluations((current) => {
      const byId = new Map(current.map((evaluation) => [evaluation.evaluation_id, evaluation]));
      for (const model of response.models) {
        if (model.evaluation) byId.set(model.evaluation.evaluation_id, model.evaluation);
      }
      return [...byId.values()].sort(
        (left, right) => new Date(right.evaluated_at).getTime() - new Date(left.evaluated_at).getTime(),
      );
    });
    const hasFailure = mergedModels.some((model) => model.status === "failed");
    const hasSuccess = mergedModels.some((model) => model.status === "completed");
    setUploadFailedStage(hasFailure ? "evaluation" : null);
    setUploadStatus(hasFailure ? (hasSuccess ? "partial" : "error") : "complete");
    setActionMessage(
      hasFailure
        ? hasSuccess
          ? "Dataset saved. Successful model results are preserved; retry the failed model when available."
          : "Dataset saved, but no model evaluation completed. Retry when the models are available."
        : "Dataset saved and provisional model evaluations completed.",
    );
    return response;
  }

  async function runUploadPipeline(
    file: File,
    idempotencyKey: string,
    existingAnalysis: AutoAnalyzeResult | null = null,
    existingImageId = "",
  ) {
    setBusyAction("upload-pipeline");
    setUploadError("");
    setUploadFailedStage(null);
    let failedStage: UploadFailureStage = existingImageId
      ? "evaluation"
      : existingAnalysis
        ? "saving"
        : "analysis";
    try {
      if (existingImageId) {
        setUploadStatus("evaluating");
        await runProvisionalEvaluation(existingImageId);
        return;
      }

      let generatedAnalysis = existingAnalysis;
      if (!generatedAnalysis) {
        failedStage = "analysis";
        setUploadStatus("analyzing");
        generatedAnalysis = await autoAnalyzeImage(file);
        setAnalysis(generatedAnalysis);
      }

      failedStage = "saving";
      setUploadStatus("saving");
      const saved = await saveDatasetRecord(file, generatedAnalysis, idempotencyKey);
      setRecords((current) => [
        saved,
        ...current.filter((record) => record.image_id !== saved.image_id),
      ]);
      setSelectedId(saved.image_id);
      setWorkflowImageId(saved.image_id);
      setActionMessage("Dataset record saved.");

      failedStage = "evaluation";
      setUploadStatus("evaluating");
      await runProvisionalEvaluation(saved.image_id);
    } catch (error) {
      setUploadError(getErrorMessage(error));
      setUploadFailedStage(failedStage);
      setUploadStatus("error");
    } finally {
      setBusyAction("");
    }
  }

  function handleImageSelected(file: File | null) {
    if (!file) return;
    const validationError = validateImageFile(file);
    if (validationError) {
      setSelectionError(validationError);
      return;
    }

    const idempotencyKey = crypto.randomUUID();
    setSelectionError("");
    setImageFile(file);
    setUploadKey(idempotencyKey);
    setAnalysis(null);
    setWorkflowImageId("");
    setProvisionalModels([]);
    setUploadError("");
    setUploadFailedStage(null);
    setActionError("");
    setActionMessage("");
    void runUploadPipeline(file, idempotencyKey);
  }

  function handleRetryUpload() {
    if (!imageFile || !uploadKey) return;
    void runUploadPipeline(imageFile, uploadKey, analysis, workflowImageId);
  }

  async function handleRetryModel(modelId: ProvisionalModelId) {
    if (!workflowImageId) return;
    setBusyAction(`retry-${modelId}`);
    setUploadError("");
    setUploadFailedStage(null);
    setUploadStatus("evaluating");
    try {
      await runProvisionalEvaluation(workflowImageId, [modelId]);
    } catch (error) {
      setUploadError(getErrorMessage(error));
      setUploadFailedStage("evaluation");
      setUploadStatus("error");
    } finally {
      setBusyAction("");
    }
  }

  async function handleEvaluateSelected() {
    if (!selectedRecord) return;
    setBusyAction("manual-evaluation");
    setWorkflowImageId(selectedRecord.image_id);
    try {
      await runProvisionalEvaluation(selectedRecord.image_id);
    } catch (error) {
      setActionError(getErrorMessage(error));
    } finally {
      setBusyAction("");
    }
  }

  async function handleSaveReferences() {
    if (!selectedRecord) return;
    const answers = selectedRecord.questions
      .filter((question) => safeText(answerDrafts[question.category]).trim() !== "")
      .map((question) => ({
        category: question.category,
        reference_answer: safeText(answerDrafts[question.category]).trim(),
      }));
    if (!answers.length) {
      setActionError("Add at least one reference answer before saving.");
      return;
    }
    await runAction("save-references", async () => {
      const updated = await updateReferenceAnswers(selectedRecord.image_id, answers);
      setRecords((current) => current.map((record) => record.image_id === updated.image_id ? updated : record));
      setActionMessage("Reference answers saved. Updated answers are now pending verification.");
    });
  }

  async function handleVerify() {
    if (!selectedRecord) return;
    const allAnswered = selectedRecord.questions.every(
      (question) => safeText(answerDrafts[question.category]).trim() !== "",
    );
    if (!allAnswered) {
      setActionError("Every category needs a reference answer before verification.");
      return;
    }
    const draftsChanged = selectedRecord.questions.some(
      (question) =>
        safeText(answerDrafts[question.category]).trim()
        !== safeText(question.reference_answer),
    );
    if (draftsChanged) {
      setActionError("Save your reference-answer edits before verifying them.");
      return;
    }
    await runAction("verify", async () => {
      const updated = await verifyReferenceAnswers(
        selectedRecord.image_id,
        selectedRecord.questions.map((question) => question.category),
      );
      setRecords((current) => current.map((record) => record.image_id === updated.image_id ? updated : record));
      setActionMessage("All reference answers verified.");
    });
  }

  async function handleApproveProposals(categories: string[]) {
    if (!selectedRecord) return;
    const draftsChanged = selectedRecord.questions.some(
      (question) =>
        safeText(answerDrafts[question.category]).trim()
        !== safeText(question.reference_answer),
    );
    if (draftsChanged) {
      setActionError("Save or discard your reference-answer edits before approving proposals.");
      return;
    }
    await runAction("approve-proposals", async () => {
      const updated = await approveProposedReferences(selectedRecord.image_id, categories);
      setRecords((current) => current.map((record) => record.image_id === updated.image_id ? updated : record));
      setAnswerDrafts(Object.fromEntries(
        updated.questions.map((question) => [
          question.category,
          safeText(question.reference_answer),
        ]),
      ));
      setActionMessage(
        categories.length === 1
          ? "Proposed answer approved and verified."
          : "Proposed answers approved and verified.",
      );
    });
  }

  async function handleEvaluate() {
    if (!selectedRecord) return;
    await runAction("evaluate", async () => {
      const result = await evaluateDatasetRecord(selectedRecord.image_id);
      setEvaluations((current) => [result, ...current.filter((item) => item.evaluation_id !== result.evaluation_id)]);
      navigate("Evaluation History");
      setActionMessage(`Evaluation completed with ${result.overall_accuracy.toFixed(1)}% accuracy.`);
    });
  }

  function renderRecentActivity() {
    const activityEvaluations = historyState === "ready" ? evaluations : [];
    const activities = buildDashboardActivities(records, activityEvaluations);
    return (
      <section className="panel recent-activity-panel">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">PROJECT TIMELINE</span>
            <h2>Recent Activity</h2>
          </div>
          <Activity size={18} className="muted-icon" />
        </div>
        {datasetState === "loading" ? (
          <StateMessage icon="loading" title="Loading recent activity" message="Fetching saved dataset records…" />
        ) : datasetState === "error" ? (
          <StateMessage
            icon="error"
            title="Recent activity unavailable"
            message={datasetError}
            action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>}
          />
        ) : historyState === "loading" ? (
          <StateMessage icon="loading" title="Loading recent activity" message="Fetching saved evaluation history…" />
        ) : (
          <>
            {historyState === "error" && (
              <div className="activity-api-warning" role="status">
                <AlertCircle size={15} />
                <span>Evaluation history could not be loaded: {historyError}. Showing saved dataset activity only.</span>
              </div>
            )}
            {activities.length === 0 ? (
              <StateMessage
                icon="empty"
                title="No recent activity"
                message="There are no timestamped dataset saves or completed evaluations to show."
              />
            ) : (
              <div className="recent-activity-list">
                {activities.map((activity) => {
                  const ActivityIcon = activity.statusClass === "activity-status-saved"
                    ? Database
                    : CheckCircle2;
                  return (
                    <article className="recent-activity-item" key={activity.id}>
                      <span className={`activity-icon ${activity.statusClass}`}>
                        <ActivityIcon size={15} />
                      </span>
                      <div className="activity-copy">
                        <div className="activity-heading">
                          <strong>{activity.title}</strong>
                          <span className={`activity-status ${activity.statusClass}`}>{activity.status}</span>
                        </div>
                        <span className="activity-filename">{activity.filename}</span>
                        {activity.detail && <small>{activity.detail}</small>}
                      </div>
                      <time dateTime={activity.timestamp}>
                        <Clock3 size={12} />
                        {formatTimestamp(activity.timestamp)}
                      </time>
                    </article>
                  );
                })}
              </div>
            )}
            <p className="activity-source-note">
              Only dataset saves and completed evaluations have persisted timestamps. Upload/analysis times and failed attempts are not stored by the current APIs, so they are not listed.
            </p>
          </>
        )}
      </section>
    );
  }

  function renderDashboard() {
    if (reportState === "loading") {
      return (
        <>
          <StateMessage icon="loading" title="Loading benchmark report" message="Connecting to the VisionLoop benchmark API…" />
          {renderRecentActivity()}
        </>
      );
    }
    if (reportState === "error") {
      return (
        <>
          <StateMessage
            icon="error"
            title="Benchmark report unavailable"
            message={reportError}
            action={<button className="text-button" onClick={() => void loadReport()}><RefreshCw size={14} /> Retry connection</button>}
          />
          {renderRecentActivity()}
        </>
      );
    }
    if (!report || report.dataset_size === 0) {
      return (
        <>
          <StateMessage icon="empty" title="No benchmark data yet" message="Add the benchmark report to the backend data folder to populate this dashboard." />
          {renderRecentActivity()}
        </>
      );
    }

    const results = report.results;
    return (
      <>
        <section className="metric-grid">
          <MetricCard label="Images evaluated" value={String(report.dataset_size)} detail="Benchmark sample" icon={FileImage} accent="cyan" />
          <MetricCard label="Base Qwen · Token F1" value={results.base_average_token_f1.toFixed(1)} suffix="%" detail="Average score" icon={Activity} accent="blue" />
          <MetricCard label="LoRA Qwen · Token F1" value={results.lora_average_token_f1.toFixed(1)} suffix="%" detail="Average score" icon={Zap} accent="violet" />
          <MetricCard label="Identical outputs" value={String(results.identical_final_outputs)} detail="Across both models" icon={GitCompareArrows} accent="green" />
          <MetricCard label="Top-token changes" value={String(results.top_token_changes)} detail="Observed changes" icon={ArrowDownRight} accent="amber" />
        </section>

        <BenchmarkNotice count={report.dataset_size} />

        <section className="dashboard-grid">
          <article className="panel comparison-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">MODEL PERFORMANCE</span>
                <h2>At-a-glance comparison</h2>
              </div>
              <button className="icon-button" aria-label="View model comparison" onClick={() => navigate("Model Comparison")}><ArrowRight size={17} /></button>
            </div>
            <div className="legend">
              <span><i className="legend-dot base-dot" /> Base Qwen</span>
              <span><i className="legend-dot lora-dot" /> LoRA Qwen</span>
            </div>
            <ComparisonRow label="Average token F1" base={results.base_average_token_f1} lora={results.lora_average_token_f1} />
            <ComparisonRow label="First-token confidence" base={results.base_average_first_token_confidence} lora={results.lora_average_first_token_confidence} />
            <div className="chart-footnote">Scores shown as reported · higher values are not proof of generalization.</div>
          </article>

          <article className="panel outcomes-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">OUTPUT CONSISTENCY</span>
                <h2>Result distribution</h2>
              </div>
              <span className="panel-icon"><BarChart3 size={18} /></span>
            </div>
            <div className="outcome-total"><strong>{report.dataset_size}</strong><span>image outputs compared</span></div>
            <div className="outcome-list">
              <Outcome label="Identical" value={results.identical_final_outputs} total={report.dataset_size} tone="cyan" />
              <Outcome label="Improved" value={results.improved_outputs} total={report.dataset_size} tone="green" />
              <Outcome label="Unchanged" value={results.unchanged_outputs} total={report.dataset_size} tone="violet" />
              <Outcome label="Declined" value={results.declined_outputs} total={report.dataset_size} tone="amber" />
            </div>
          </article>
        </section>

        <section className="bottom-grid">
          <article className="panel api-panel">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">DATA SOURCE</span>
                <h2>Live backend connection</h2>
              </div>
              <span className="connected-badge"><span /> Connected</span>
            </div>
            <div className="api-route"><span className="method-chip">GET</span><code>{API_BASE_URL.replace(/^https?:\/\//, "")}/benchmark/report</code><CheckCircle2 size={16} /></div>
            <div className="api-route"><span className="method-chip">GET</span><code>{API_BASE_URL.replace(/^https?:\/\//, "")}/dataset</code><CheckCircle2 size={16} /></div>
          </article>
          <article className="panel dataset-summary">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">IMAGE DATASET</span>
                <h2>Dataset overview</h2>
              </div>
              <Database size={18} className="muted-icon" />
            </div>
            {datasetState === "loading" ? <span className="inline-loading"><LoaderCircle size={14} className="spin" /> Loading dataset…</span> :
              datasetState === "error" ? <p className="inline-error">{datasetError}</p> :
                <><div className="summary-count">{records.length}<span> saved images</span></div><button className="text-button" onClick={() => navigate("Image Dataset")}>Explore dataset <ArrowRight size={14} /></button></>}
          </article>
        </section>
        {renderRecentActivity()}
      </>
    );
  }

  function renderSavedEvaluationDetails() {
    const recordsByImageId = new Map(records.map((record) => [record.image_id, record]));

    return (
      <section className="panel saved-evaluation-section">
        <div className="panel-heading">
          <div>
            <span className="eyebrow">PERSISTED EVALUATIONS</span>
            <h2>Per-image detailed results</h2>
          </div>
          <span className="count-pill">
            {historyState === "ready" ? `${evaluations.length} evaluations` : "—"}
          </span>
        </div>
        <p className="saved-evaluation-note">
          Accuracy and answer outcomes come from saved evaluation records. Token F1 is only
          available in the aggregate benchmark report; it is not persisted per image.
        </p>
        {datasetState === "loading" || historyState === "loading" ? (
          <StateMessage icon="loading" title="Loading saved evaluations" message="Fetching evaluation history for dataset images…" />
        ) : datasetState === "error" ? (
          <StateMessage
            icon="error"
            title="Dataset unavailable"
            message={datasetError}
            action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>}
          />
        ) : historyState === "error" ? (
          <StateMessage
            icon="error"
            title="Evaluation details unavailable"
            message={historyError}
            action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>}
          />
        ) : evaluations.length === 0 ? (
          <StateMessage icon="empty" title="No saved evaluations" message="Per-image results will appear here after an evaluation has been saved." />
        ) : (
          <div className="saved-evaluation-list">
            {evaluations.map((evaluation) => {
              const record = recordsByImageId.get(evaluation.image_id);
              const filename = safeText(record?.image_filename).trim() || "Image filename unavailable";
              const modelName = safeText(evaluation.evaluated_model_name).trim() || "Not recorded";
              const isProvisional = evaluation.is_provisional === true;
              const usesProposedReference =
                isProvisional || evaluation.reference_source === "ai_proposed";
              const evaluationKind = isProvisional
                ? "Provisional · AI-proposed reference"
                : evaluation.reference_source === "ai_proposed"
                  ? "AI-proposed reference"
                  : "Verified reference";

              return (
                <article className="benchmark-evaluation-card" key={evaluation.evaluation_id}>
                  <div className="benchmark-evaluation-heading">
                    <div className="benchmark-evaluation-title">
                      <span className="eyebrow">IMAGE</span>
                      <h3>{filename}</h3>
                    </div>
                    <span className={`status-pill ${usesProposedReference ? "status-pending" : "status-verified"}`}>
                      {evaluationKind}
                    </span>
                  </div>
                  <div className="benchmark-evaluation-metrics">
                    <div className="benchmark-evaluation-model">
                      <span>Model</span>
                      <strong>{modelName}</strong>
                    </div>
                    <div className="benchmark-evaluation-time">
                      <span>Evaluated</span>
                      <time dateTime={evaluation.evaluated_at}>{formatTimestamp(evaluation.evaluated_at)}</time>
                    </div>
                    <div>
                      <span>Correct</span>
                      <strong>{evaluation.correct_count}</strong>
                    </div>
                    <div>
                      <span>Incorrect</span>
                      <strong>{evaluation.incorrect_count}</strong>
                    </div>
                    <div>
                      <span>Accuracy</span>
                      <strong>{evaluation.overall_accuracy.toFixed(1)}%</strong>
                    </div>
                  </div>
                  <EvaluationQuestionDetails evaluation={evaluation} />
                </article>
              );
            })}
          </div>
        )}
      </section>
    );
  }

  function renderBenchmarkResults() {
    const hasBenchmarkReport = reportState === "ready" && report !== null && report.dataset_size > 0;
    return (
      <>
        {reportState === "loading" && <StateMessage icon="loading" title="Loading results" message="Fetching the benchmark report…" />}
        {reportState === "error" && <StateMessage icon="error" title="Results unavailable" message={reportError} action={<button className="text-button" onClick={() => void loadReport()}><RefreshCw size={14} /> Retry</button>} />}
        {reportState === "ready" && !hasBenchmarkReport && <StateMessage icon="empty" title="No benchmark results" message="There is no aggregate benchmark report available yet." />}
        {hasBenchmarkReport && report && (
          <>
            <BenchmarkNotice count={report.dataset_size} />
            <div className="results-layout">
              <article className="panel results-main">
                <div className="panel-heading">
                  <div><span className="eyebrow">BENCHMARK SUMMARY</span><h2>{report.benchmark_type}</h2></div>
                  <span className="count-pill">{report.dataset_size} images</span>
                </div>
                <div className="result-table">
                  <div className="result-table-head"><span>Metric</span><span>Base Qwen</span><span>LoRA Qwen</span></div>
                  <div><span>Average token F1</span><strong>{report.results.base_average_token_f1.toFixed(1)}%</strong><strong>{report.results.lora_average_token_f1.toFixed(1)}%</strong></div>
                  <div><span>Exact matches</span><strong>{report.results.base_exact_matches}</strong><strong>{report.results.lora_exact_matches}</strong></div>
                  <div><span>First-token confidence</span><strong>{report.results.base_average_first_token_confidence.toFixed(4)}%</strong><strong>{report.results.lora_average_first_token_confidence.toFixed(4)}%</strong></div>
                </div>
              </article>
              <article className="panel results-outcomes">
                <div className="panel-heading"><div><span className="eyebrow">OUTPUT CHANGES</span><h2>Per-image outcomes</h2></div></div>
                <Outcome label="Identical final outputs" value={report.results.identical_final_outputs} total={report.dataset_size} tone="cyan" />
                <Outcome label="Improved outputs" value={report.results.improved_outputs} total={report.dataset_size} tone="green" />
                <Outcome label="Unchanged outputs" value={report.results.unchanged_outputs} total={report.dataset_size} tone="violet" />
                <Outcome label="Declined outputs" value={report.results.declined_outputs} total={report.dataset_size} tone="amber" />
                <div className="token-change"><span>Top-token changes</span><strong>{report.results.top_token_changes}</strong></div>
              </article>
            </div>
          </>
        )}
        {renderSavedEvaluationDetails()}
      </>
    );
  }

  function renderModelComparison() {
    if (reportState === "loading" || reportState === "error" || !report || report.dataset_size === 0) {
      return (
        <>
          <StrictComparisonPanel
            report={comparisonReport}
            state={comparisonState}
            error={comparisonError}
            onRetry={() => void loadComparison()}
          />
          <SemanticEvaluationPanel
            report={semanticReport}
            state={semanticState}
            error={semanticError}
            onRetry={() => void loadSemanticEvaluation()}
          />
          {reportState === "loading" && (
            <StateMessage icon="loading" title="Loading aggregate report" message="Fetching additional benchmark metrics…" />
          )}
          {reportState === "error" && (
            <StateMessage
              icon="error"
              title="Aggregate report unavailable"
              message={reportError}
              action={<button className="text-button" onClick={() => void loadReport()}><RefreshCw size={14} /> Retry</button>}
            />
          )}
          {reportState === "ready" && (!report || report.dataset_size === 0) && (
            <StateMessage icon="empty" title="No aggregate report" message="Additional aggregate benchmark metrics are unavailable." />
          )}
        </>
      );
    }
    const results = report.results;
    const loraModel = ollamaModelStatus?.models.find((model) => model.model_id === "lora_qwen");
    const loraAvailable = ollamaStatusState === "ready" && loraModel?.available === true;
    const provisionalGroups = records.map((record) => {
      const imageResults = evaluations.filter(
        (evaluation) =>
          evaluation.image_id === record.image_id
          && evaluation.is_provisional
          && evaluation.reference_source === "ai_proposed",
      );
      return {
        record,
        base: imageResults.find((evaluation) => evaluation.evaluated_model_name?.includes("(Base")),
        lora: loraAvailable
          ? imageResults.find((evaluation) => evaluation.evaluated_model_name?.includes("LoRA"))
          : undefined,
      };
    }).filter((group) => group.base || group.lora);
    const pairedAccuracyDeltas = provisionalGroups.flatMap(({ base, lora }) =>
      base && lora ? [lora.overall_accuracy - base.overall_accuracy] : [],
    );
    const meanPairedAccuracyDelta = pairedAccuracyDeltas.length > 0
      ? pairedAccuracyDeltas.reduce((total, delta) => total + delta, 0) / pairedAccuracyDeltas.length
      : null;
    return (
      <>
        <StrictComparisonPanel
          report={comparisonReport}
          state={comparisonState}
          error={comparisonError}
          onRetry={() => void loadComparison()}
        />
        <SemanticEvaluationPanel
          report={semanticReport}
          state={semanticState}
          error={semanticError}
          onRetry={() => void loadSemanticEvaluation()}
        />
        <BenchmarkNotice count={report.dataset_size} />
        <article className="panel model-status-panel">
          <div className="panel-heading">
            <div><span className="eyebrow">LOCAL OLLAMA STATUS</span><h2>Base Qwen and VisionLoop LoRA</h2></div>
            <button className="text-button" disabled={ollamaStatusState === "loading"} onClick={() => void loadOllamaModelStatus()}>
              {ollamaStatusState === "loading" ? <LoaderCircle size={14} className="spin" /> : <RefreshCw size={14} />}
              Refresh status
            </button>
          </div>
          <p className="note-copy">Availability checks only whether each named model is installed. Scores below use saved, real provisional evaluations and are never copied between models.</p>
          {ollamaStatusState === "loading" && (
            <span className="inline-loading"><LoaderCircle size={14} className="spin" /> Checking local Ollama models…</span>
          )}
          {ollamaStatusState === "error" && (
            <StateMessage
              icon="error"
              title="Ollama status unavailable"
              message={ollamaStatusError}
              action={<button className="text-button" onClick={() => void loadOllamaModelStatus()}><RefreshCw size={14} /> Retry status check</button>}
            />
          )}
          {ollamaStatusState === "ready" && ollamaModelStatus && (
            <>
              <div className="model-status-grid">
                {ollamaModelStatus.models.map((model) => {
                  const modelAvailable = model.available === true;
                  const loraPaused = model.model_id === "lora_qwen" && !modelAvailable;
                  const modelEvaluations = evaluations.filter(
                    (evaluation) =>
                      evaluation.is_provisional
                      && evaluation.reference_source === "ai_proposed"
                      && (
                        model.model_id === "base_qwen"
                          ? evaluation.evaluated_model_name?.includes("(Base")
                          : evaluation.evaluated_model_name?.includes("LoRA")
                      ),
                  );
                  const averageScore = modelEvaluations.length > 0
                    ? modelEvaluations.reduce((total, evaluation) => total + evaluation.overall_accuracy, 0)
                      / modelEvaluations.length
                    : null;
                  return (
                    <div className="model-status-card" key={model.model_id}>
                      <div className="model-status-heading">
                        <div>
                          <strong>{model.model_name}</strong>
                          <small>Ollama model: {model.ollama_model}</small>
                        </div>
                        <span className={`status-pill ${modelAvailable ? "status-available" : loraPaused ? "status-paused" : "status-unavailable"}`}>
                          {modelAvailable ? "Available / Ready" : loraPaused ? "Paused — model not installed" : "Unavailable"}
                        </span>
                      </div>
                      {loraPaused ? (
                        <p className="model-paused-note">
                          {model.ollama_model} is not currently installed in Ollama. LoRA inference and comparison results are unavailable until a compatible runtime/model is configured.
                        </p>
                      ) : (
                        <>
                          <div className="model-status-metrics">
                            <div><span>Saved provisional runs</span><strong>{modelEvaluations.length}</strong></div>
                            <div>
                              <span>Mean saved accuracy</span>
                              <strong>{averageScore === null ? "—" : `${averageScore.toFixed(1)}%`}</strong>
                            </div>
                          </div>
                          {model.error && <p className="inline-error">{model.error}</p>}
                        </>
                      )}
                    </div>
                  );
                })}
              </div>
              <div className="model-delta-summary">
                <span>Mean matched-image accuracy change (LoRA − Base)</span>
                <strong>
                  {!loraAvailable
                    ? "Unavailable"
                    : meanPairedAccuracyDelta === null
                    ? "No paired results yet"
                    : `${meanPairedAccuracyDelta > 0 ? "+" : ""}${meanPairedAccuracyDelta.toFixed(1)} pts`}
                </strong>
                <small>
                  {!loraAvailable
                    ? "No LoRA comparison is shown until visionloop-qwen-lora is installed in a compatible runtime."
                    : meanPairedAccuracyDelta === null
                    ? "Both models must have saved results for the same image before a difference is calculated."
                    : `Calculated from ${pairedAccuracyDeltas.length} images evaluated by both models.`}
                </small>
              </div>
            </>
          )}
        </article>
        <div className="comparison-page-grid">
          <article className="panel comparison-detail">
            <div className="panel-heading">
              <div><span className="eyebrow">QUALITY METRICS</span><h2>{loraAvailable ? "Base vs fine-tuned model" : "Base Qwen; LoRA paused"}</h2></div>
              <span className="panel-icon"><GitCompareArrows size={18} /></span>
            </div>
            <div className="legend">
              <span><i className="legend-dot base-dot" /> Base Qwen</span>
              <span><i className="legend-dot lora-dot" /> {loraAvailable ? "LoRA Qwen" : "LoRA Qwen · paused"}</span>
            </div>
            <ComparisonRow label="Average token F1" base={results.base_average_token_f1} lora={results.lora_average_token_f1} loraAvailable={loraAvailable} />
            <ComparisonRow label="First-token confidence" base={results.base_average_first_token_confidence} lora={results.lora_average_first_token_confidence} loraAvailable={loraAvailable} />
            <div className="chart-axis"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
          </article>
          <article className="panel comparison-notes">
            <div className="panel-heading"><div><span className="eyebrow">OBSERVATIONS</span><h2>What this report says</h2></div><Sparkles size={18} className="muted-icon" /></div>
            <div className="observation-row"><span>Average token F1 change</span><strong>{loraAvailable ? `${(results.lora_average_token_f1 - results.base_average_token_f1).toFixed(1)} pts` : "Unavailable"}</strong></div>
            <div className="observation-row"><span>Exact matches · Base</span><strong>{results.base_exact_matches}</strong></div>
            <div className="observation-row"><span>Exact matches · LoRA</span><strong>{loraAvailable ? results.lora_exact_matches : "Unavailable"}</strong></div>
            <div className="observation-row"><span>Identical final outputs</span><strong>{loraAvailable ? `${results.identical_final_outputs} / ${report.dataset_size}` : "Unavailable"}</strong></div>
            <p className="note-copy">
              {loraAvailable
                ? "Metrics are reproduced from the supplied report. This comparison alone is not evidence that fine-tuning improves performance beyond this sample."
                : "LoRA comparison results are withheld while the runtime is paused. Existing benchmark data remains preserved on the Benchmark Results page."}
            </p>
          </article>
        </div>
        <article className="panel provisional-comparison-panel">
          <div className="panel-heading">
            <div><span className="eyebrow">PER-IMAGE MODEL RESULTS</span><h2>Provisional comparison</h2></div>
            <span className="status-pill status-pending">PROVISIONAL / AI-REFERENCE-BASED</span>
          </div>
          <p className="note-copy">These scores compare model answers with unverified AI-proposed references; they are not verified benchmark results.</p>
          {provisionalGroups.length === 0
            ? <p className="empty-comparison">No provisional model evaluations have been saved yet.</p>
            : <div className="provisional-comparison-list">
              {provisionalGroups.map(({ record, base, lora }) => (
                <div className="provisional-comparison-row" key={record.image_id}>
                  <strong>{record.image_filename || "Dataset image"}</strong>
                  <span>Base Qwen: {base ? `${base.overall_accuracy.toFixed(1)}%` : "not available"}</span>
                  <span>LoRA Qwen: {loraAvailable ? (lora ? `${lora.overall_accuracy.toFixed(1)}%` : "not available") : "paused — model not installed"}</span>
                  <b>
                    Difference: {!loraAvailable
                      ? "unavailable"
                      : base && lora
                      ? `${(lora.overall_accuracy - base.overall_accuracy).toFixed(1)} pts`
                      : "not comparable"}
                  </b>
                </div>
              ))}
            </div>}
        </article>
      </>
    );
  }

  function renderDataset() {
    const workflowHasSavedRecord = Boolean(workflowImageId);
    const visibleSelectedRecord = filteredRecords.find((record) => record.image_id === selectedId) ?? null;
    const hasActiveFilters =
      searchText.trim() !== ""
      || evaluationStatusFilter !== "all"
      || referenceStatusFilter !== "all";
    const analysisStepClass = uploadFailedStage === "analysis"
      ? "step-failed"
      : analysis
        ? "step-done"
        : uploadStatus === "analyzing"
          ? "step-active"
          : "";
    const savingStepClass = uploadFailedStage === "saving"
      ? "step-failed"
      : workflowHasSavedRecord
        ? "step-done"
        : uploadStatus === "saving"
          ? "step-active"
          : "";
    const evaluationStepClass = uploadFailedStage === "evaluation"
      ? "step-failed"
      : uploadStatus === "evaluating"
        ? "step-active"
        : uploadStatus === "complete"
          ? "step-done"
          : "";
    const failureMessage = uploadFailedStage === "analysis"
      ? "AI analysis failed. The dataset was not saved."
      : uploadFailedStage === "saving"
        ? "Dataset save failed. No saved record was confirmed."
        : uploadFailedStage === "evaluation"
          ? "Evaluation failed. The dataset is saved and evaluation can be retried."
          : "Image processing did not complete.";
    return (
      <>
        <section className="upload-panel panel">
          <div className="upload-copy">
            <span className="eyebrow">AUTOMATED IMAGE WORKFLOW</span>
            <h2>Upload an image to begin</h2>
            <p>Analysis, dataset saving, and available provisional model evaluations start automatically. AI references remain unverified.</p>
          </div>
          <div className="upload-controls">
            <label className="file-picker">
              <Upload size={17} />
              <span>{imageFile ? "Replace image" : "Choose image"}</span>
              <input
                type="file"
                accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp"
                disabled={!!busyAction}
                onChange={(event) => {
                  handleImageSelected(event.target.files?.[0] ?? null);
                  event.target.value = "";
                }}
              />
            </label>
          </div>
          {selectionError && <p className="upload-validation-error" role="alert">{selectionError}</p>}
          {imageFile && (
            <div className="selected-image-preview">
              {imagePreviewUrl && <img src={imagePreviewUrl} alt={`Preview of ${imageFile.name}`} />}
              <div>
                <strong>Selected image</strong>
                <span className="selected-image-name">{imageFile.name}</span>
                <span>{formatFileSize(imageFile.size)}</span>
              </div>
            </div>
          )}
          {uploadStatus !== "idle" && (
            <div className={`upload-progress upload-progress-${uploadStatus}`} role="status" aria-live="polite">
              <div className="upload-progress-title">
                {["analyzing", "saving", "evaluating"].includes(uploadStatus)
                  ? <LoaderCircle size={15} className="spin" />
                  : uploadStatus === "complete"
                    ? <CheckCircle2 size={15} />
                    : <AlertCircle size={15} />}
                <strong>
                  {uploadStatus === "analyzing" && "AI analysis running…"}
                  {uploadStatus === "saving" && "Saving dataset…"}
                  {uploadStatus === "evaluating" && "Evaluation running…"}
                  {uploadStatus === "complete" && "Completed. Dataset saved and model evaluations finished."}
                  {uploadStatus === "partial" && "Dataset saved; one or more model evaluations failed."}
                  {uploadStatus === "error" && failureMessage}
                </strong>
              </div>
              <div className="workflow-steps">
                <span className={imageFile ? "step-done" : ""}>Image selected</span>
                <span className={analysisStepClass}>AI analysis running</span>
                <span className={savingStepClass}>Saving dataset</span>
                <span className={workflowHasSavedRecord ? "step-done" : ""}>Dataset saved</span>
                <span className={evaluationStepClass}>Evaluation running</span>
                <span className={uploadStatus === "complete" ? "step-done" : ""}>Completed</span>
              </div>
              {uploadError && <p className="inline-error">{uploadError}</p>}
              {(uploadStatus === "error" || uploadStatus === "partial") && (
                <button className="text-button workflow-retry" disabled={!!busyAction} onClick={handleRetryUpload}>
                  <RefreshCw size={14} /> {uploadStatus === "partial" ? "Retry failed evaluations" : `Retry ${uploadFailedStage ?? "workflow"}`}
                </button>
              )}
              {provisionalModels.length > 0 && (
                <div className="provisional-run-list">
                  {provisionalModels.map((model) => (
                    <div className="provisional-run-item" key={model.model_id}>
                      <strong>{model.model_name}</strong>
                      <span className="status-pill status-pending">
                        {model.status === "completed" ? "Completed · provisional" : "Unavailable"}
                      </span>
                      {model.evaluation && (
                        <span className="provisional-run-score">
                          {model.evaluation.overall_accuracy.toFixed(1)}% · {model.evaluation.correct_count}/{model.evaluation.correct_count + model.evaluation.incorrect_count} correct
                        </span>
                      )}
                      {model.error && <p className="inline-error">{model.error}</p>}
                      {model.status === "failed" && (
                        <button className="text-button" disabled={!!busyAction} onClick={() => void handleRetryModel(model.model_id)}>
                          <RefreshCw size={13} /> Retry this model
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </div>
          )}
        </section>

        {analysis && (
          <section className="panel analysis-preview">
            <div className="panel-heading">
              <div>
                <span className="eyebrow">{workflowHasSavedRecord ? "SAVED ANALYSIS" : "ANALYSIS PREVIEW"}</span>
                <h2>Generated image understanding</h2>
              </div>
              <span className={`status-pill ${workflowHasSavedRecord ? "status-verified" : "status-pending"}`}>
                {workflowHasSavedRecord
                  ? "Dataset saved"
                  : uploadFailedStage === "saving"
                    ? "Save failed"
                    : uploadStatus === "saving"
                      ? "Saving dataset…"
                      : "Not saved"}
              </span>
            </div>
            <p className="analysis-description">{analysis.image_description}</p>
            <div className="analysis-section-title">AI-generated answers</div>
            <div className="analysis-answers">
              {analysis.answers.map((answer) => <div key={answer.category}><span>{answer.category}</span><p>{answer.answer}</p></div>)}
            </div>
            <div className="proposal-preview">
              <div className="proposal-preview-heading">
                <strong>Independent proposed reference answers</strong>
                <span className="status-pill status-pending">AI-generated / unverified</span>
              </div>
              <p>These suggestions are not ground truth unless you approve them after saving.</p>
              <div className="analysis-answers">
                {(analysis.proposed_reference_answers ?? []).map((answer) => (
                  <div key={answer.category}>
                    <span>{answer.category}</span>
                    <small>{answer.question}</small>
                    <p>{answer.answer}</p>
                  </div>
                ))}
              </div>
            </div>
          </section>
        )}

        {actionMessage && page === "Image Dataset" && <div className="success-banner"><CheckCircle2 size={16} />{actionMessage}</div>}
        {actionError && page === "Image Dataset" && <div className="error-banner"><AlertCircle size={16} />{actionError}</div>}

        <section className="dataset-workspace">
          <article className="panel dataset-list-panel">
            <div className="panel-heading">
              <div><span className="eyebrow">SAVED RECORDS</span><h2>Image Dataset <span className="count-pill">{records.length}</span></h2></div>
              <button className="icon-button" aria-label="Refresh dataset" onClick={() => void loadDataset()}><RefreshCw size={16} /></button>
            </div>
            <label className="search-field"><Search size={16} /><input aria-label="Search dataset by filename" placeholder="Search by filename…" value={searchText} onChange={(event) => setSearchText(event.target.value)} /><kbd>⌘ K</kbd></label>
            <div className="dataset-filter-row">
              <label className="dataset-filter">
                <span>Evaluation</span>
                <select
                  aria-label="Filter by evaluation status"
                  value={evaluationStatusFilter}
                  disabled={historyState !== "ready"}
                  onChange={(event) => {
                    const value = event.currentTarget.value;
                    if (value === "all" || value === "evaluated" || value === "not-evaluated") {
                      setEvaluationStatusFilter(value);
                    }
                  }}
                >
                  <option value="all">All statuses</option>
                  <option value="evaluated">Evaluated</option>
                  <option value="not-evaluated">Not evaluated</option>
                </select>
              </label>
              <label className="dataset-filter">
                <span>Reference</span>
                <select
                  aria-label="Filter by reference status"
                  value={referenceStatusFilter}
                  onChange={(event) => {
                    const value = event.currentTarget.value;
                    if (value === "all" || value === "unverified" || value === "verified") {
                      setReferenceStatusFilter(value);
                    }
                  }}
                >
                  <option value="all">All statuses</option>
                  <option value="unverified">AI-generated / Unverified</option>
                  <option value="verified">Verified</option>
                </select>
              </label>
            </div>
            <div className="dataset-results-meta">
              <span>{filteredRecords.length} of {records.length} records match</span>
              <button
                type="button"
                className="text-button clear-filters"
                disabled={!hasActiveFilters}
                onClick={() => {
                  setSearchText("");
                  setEvaluationStatusFilter("all");
                  setReferenceStatusFilter("all");
                }}
              >
                Clear filters
              </button>
            </div>
            {historyState === "loading" && <p className="dataset-filter-note">Loading saved evaluation status…</p>}
            {historyState === "error" && <p className="dataset-filter-note filter-error">Evaluation status unavailable: {historyError}</p>}
            {datasetState === "loading" ? <StateMessage icon="loading" title="Loading dataset" message="Reading saved image records…" /> :
              datasetState === "error" ? <StateMessage icon="error" title="Dataset unavailable" message={datasetError} action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>} /> :
                filteredRecords.length === 0 ? <StateMessage icon="empty" title={records.length ? "No matching images" : "Your dataset is empty"} message={records.length ? "No saved images match the current filters. Adjust or clear filters." : "Analyze an image above to create your first dataset record."} /> :
                  <div className="record-list">
                    {filteredRecords.map((record) => {
                      const verified = record.questions.filter((question) => question.verification_status === "verified").length;
                      const filename = safeText(record.image_filename).trim() || "Untitled image";
                      return (
                        <div
                          className={`record-item ${record.image_id === selectedId ? "selected" : ""}`}
                          key={record.image_id}
                        >
                          <DatasetThumbnail record={record} onPreview={setPreviewRecord} />
                          <button
                            type="button"
                            className="record-item-select"
                            aria-pressed={record.image_id === selectedId}
                            onClick={() => setSelectedId(record.image_id)}
                          >
                            <span className="record-copy"><strong>{filename}</strong><small>{formatDate(record.created_at)}</small><small>{verified}/{record.questions.length} verified</small></span>
                            <ChevronRight size={15} className="record-chevron" />
                          </button>
                        </div>
                      );
                    })}
                  </div>}
          </article>

          <article className="panel record-detail-panel">
            {visibleSelectedRecord ? (
              <>
                <div className="panel-heading detail-heading">
                  <div><span className="eyebrow">IMAGE RECORD</span><h2>{safeText(visibleSelectedRecord.image_filename).trim() || "Untitled image"}</h2></div>
                  <span className={`status-pill ${visibleSelectedRecord.questions.every((question) => question.verification_status === "verified") ? "status-verified" : "status-pending"}`}>
                    {visibleSelectedRecord.questions.every((question) => question.verification_status === "verified") ? <CheckCircle2 size={13} /> : <Clock3 size={13} />}
                    {visibleSelectedRecord.questions.every((question) => question.verification_status === "verified") ? "Verified" : "Pending review"}
                  </span>
                </div>
                <p className="record-description">{visibleSelectedRecord.image_description}</p>
                <div className="question-list">
                  {visibleSelectedRecord.questions.map((question, index) => {
                    const proposedReferenceAnswer = safeText(
                      question.proposed_reference_answer,
                    ).trim();
                    return (
                      <div className="question-card" key={`${question.category}-${index}`}>
                        <div className="question-meta"><span>{question.category}</span><span className={question.verification_status === "verified" ? "verified-text" : "pending-text"}>{question.verification_status}</span></div>
                        <p className="question-prompt">{question.question}</p>
                        <div className="answer-pair"><span>AI answer</span><p>{question.ai_answer}</p></div>
                        {proposedReferenceAnswer && (
                          <div className="proposed-answer">
                            <div className="proposed-answer-heading">
                              <span>Proposed reference</span>
                              <span className={isProposalApproved(question) ? "verified-text" : "pending-text"}>
                                {isProposalApproved(question) ? "Approved" : "AI-generated / unverified"}
                              </span>
                            </div>
                            <p>{proposedReferenceAnswer}</p>
                            {!isProposalApproved(question) && (
                              <button
                                className="secondary-button proposal-approve-button"
                                disabled={!!busyAction}
                                onClick={() => void handleApproveProposals([question.category])}
                              >
                                Approve proposed answer
                              </button>
                            )}
                          </div>
                        )}
                        <label className="reference-field"><span>Reference answer</span><textarea rows={2} value={answerDrafts[question.category] ?? ""} placeholder="Add a verified reference…" onChange={(event) => setAnswerDrafts((current) => ({ ...current, [question.category]: event.target.value }))} /></label>
                      </div>
                    );
                  })}
                </div>
                <div className="record-actions">
                  {pendingProposalCategories.length > 0 && (
                    <button
                      className="secondary-button"
                      disabled={!!busyAction}
                      onClick={() => void handleApproveProposals(pendingProposalCategories)}
                    >
                      {busyAction === "approve-proposals" ? <LoaderCircle size={15} className="spin" /> : <Check size={15} />}
                      Approve all proposed answers
                    </button>
                  )}
                  <button className="secondary-button" disabled={!!busyAction} onClick={() => void handleSaveReferences()}>
                    {busyAction === "save-references" ? <LoaderCircle size={15} className="spin" /> : <Save size={15} />} Save references
                  </button>
                  <button className="secondary-button" disabled={!!busyAction} onClick={() => void handleVerify()}>
                    {busyAction === "verify" ? <LoaderCircle size={15} className="spin" /> : <Check size={15} />} Verify all
                  </button>
                  <button className="secondary-button" disabled={!!busyAction || !visibleSelectedRecord.questions.every((question) => safeText(question.proposed_reference_answer).trim() !== "")} onClick={() => void handleEvaluateSelected()}>
                    {busyAction === "manual-evaluation" ? <LoaderCircle size={15} className="spin" /> : <RefreshCw size={15} />} Run / retry provisional models
                  </button>
                  <button className="primary-button" disabled={!!busyAction || !visibleSelectedRecord.questions.every((question) => question.verification_status === "verified")} onClick={() => void handleEvaluate()}>
                    {busyAction === "evaluate" ? <LoaderCircle size={15} className="spin" /> : <Zap size={15} />} Evaluate
                  </button>
                </div>
                <p className="action-hint">Qwen comparisons use proposed references and remain provisional. The separate verified evaluation requires approved reference answers.</p>
              </>
            ) : <StateMessage icon={datasetState === "loading" ? "loading" : "empty"} title={selectedRecord ? "Image hidden by filters" : "Select an image"} message={selectedRecord ? "Clear filters or choose a matching image to review its saved answers." : "Choose a saved record to review answers and evaluation status."} />}
          </article>
        </section>
      </>
    );
  }

  function renderHistory() {
    if (datasetState === "loading" || historyState === "loading") return <StateMessage icon="loading" title="Loading evaluation history" message="Collecting saved evaluations for your dataset…" />;
    if (datasetState === "error") return <StateMessage icon="error" title="Dataset unavailable" message={datasetError} action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>} />;
    if (historyState === "error") return <StateMessage icon="error" title="History unavailable" message={historyError} action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>} />;
    if (evaluations.length === 0) return <StateMessage icon="empty" title="No evaluations yet" message="Automated provisional results and verified-reference evaluations appear here after they run from the Image Dataset." />;
    const hasHistorySearch = historySearchText.trim() !== "";

    return (
      <section className="history-workspace">
        <article className="panel history-image-picker">
          <div className="panel-heading">
            <div>
              <span className="eyebrow">SAVED RESULTS</span>
              <h2>Images <span className="count-pill">{historyImageRecords.length}</span></h2>
            </div>
          </div>
          <label className="search-field history-search-field">
            <Search size={16} />
            <input
              aria-label="Search evaluation history by image filename"
              placeholder="Search image filename…"
              value={historySearchText}
              onChange={(event) => setHistorySearchText(event.target.value)}
            />
          </label>
          <div className="history-search-meta">
            <span>{filteredHistoryImageRecords.length} matching images</span>
            <button
              type="button"
              className="text-button"
              disabled={!hasHistorySearch}
              onClick={() => setHistorySearchText("")}
            >
              Clear search
            </button>
          </div>
          {filteredHistoryImageRecords.length === 0 ? (
            <StateMessage
              icon="empty"
              title="No matching images"
              message="Try another filename or clear the search."
            />
          ) : (
            <div className="history-image-list">
              {filteredHistoryImageRecords.map((record) => {
                const imageEvaluations = evaluations.filter(
                  (evaluation) => evaluation.image_id === record.image_id,
                );
                const latestEvaluation = imageEvaluations[0];
                const filename = safeText(record.image_filename).trim() || "Image filename unavailable";

                return (
                  <button
                    type="button"
                    className={`history-image-option ${record.image_id === selectedHistoryRecord?.image_id ? "selected" : ""}`}
                    key={record.image_id}
                    aria-pressed={record.image_id === selectedHistoryRecord?.image_id}
                    onClick={() => setHistorySelectedImageId(record.image_id)}
                  >
                    <FileImage size={17} />
                    <span>
                      <strong>{filename}</strong>
                      <small>{imageEvaluations.length} saved evaluations</small>
                      {latestEvaluation && (
                        <time dateTime={latestEvaluation.evaluated_at}>
                          Latest · {formatTimestamp(latestEvaluation.evaluated_at)}
                        </time>
                      )}
                    </span>
                  </button>
                );
              })}
            </div>
          )}
        </article>

        <section className="history-image-results">
          {selectedHistoryRecord ? (
            <>
              <div className="panel-heading history-results-heading">
                <div>
                  <span className="eyebrow">EVALUATION HISTORY</span>
                  <h2>{safeText(selectedHistoryRecord.image_filename).trim() || "Image filename unavailable"}</h2>
                </div>
                <span className="count-pill">{selectedHistoryEvaluations.length} evaluations</span>
              </div>
              <div className="history-detail-list">
                {selectedHistoryEvaluations.map((evaluation) => {
                  const isProvisional = evaluation.is_provisional === true;
                  const usesProposedReference = evaluation.reference_source === "ai_proposed";
                  const modelName = safeText(evaluation.evaluated_model_name).trim();
                  const evaluationStatus = isProvisional
                    ? "Provisional evaluation"
                    : usesProposedReference
                      ? "AI-reference-based evaluation"
                      : "Verified-reference evaluation";

                  return (
                    <article className="panel history-detail-card" key={evaluation.evaluation_id}>
                      <div className="history-detail-heading">
                        <time dateTime={evaluation.evaluated_at}>
                          <Clock3 size={13} />
                          {formatTimestamp(evaluation.evaluated_at)}
                        </time>
                        <div className="history-status-pills">
                          <span className={`status-pill ${isProvisional || usesProposedReference ? "status-pending" : "status-verified"}`}>
                            {evaluationStatus}
                          </span>
                          <span className={`status-pill ${usesProposedReference ? "status-pending" : "status-verified"}`}>
                            {usesProposedReference
                              ? "AI-generated / unverified references"
                              : "Verified references"}
                          </span>
                        </div>
                      </div>
                      {modelName && (
                        <div className="history-model-name">
                          <span>Model</span>
                          <strong>{modelName}</strong>
                        </div>
                      )}
                      <div className="history-detail-metrics">
                        <div><span>Accuracy</span><strong>{evaluation.overall_accuracy.toFixed(1)}%</strong></div>
                        <div><span>Correct</span><strong>{evaluation.correct_count}</strong></div>
                        <div><span>Incorrect</span><strong>{evaluation.incorrect_count}</strong></div>
                      </div>
                      <EvaluationQuestionDetails evaluation={evaluation} />
                    </article>
                  );
                })}
              </div>
            </>
          ) : (
            <StateMessage icon="empty" title="Select an image" message="Choose an image with saved evaluations to review its history." />
          )}
        </section>
      </section>
    );
  }

  function renderContent() {
    if (page === "Dashboard") return renderDashboard();
    if (page === "Image Dataset") return renderDataset();
    if (page === "Synthetic Review" && authUser) {
      return <SyntheticReferenceReview currentUser={authUser} />;
    }
    if (page === "Model Evaluation") return <ModelEvaluation />;
    if (page === "Benchmark Results") return renderBenchmarkResults();
    if (page === "Model Comparison") return renderModelComparison();
    return renderHistory();
  }

  const pageDescriptions: Record<Page, string> = {
    Dashboard: "A clear view of your model benchmark and image evaluation workspace.",
    "Image Dataset": "Upload images for automatic analysis, saving, and provisional model evaluation.",
    "Synthetic Review": "Review Industrial Safety and Road Traffic Safety references against visible image evidence.",
    "Model Evaluation": "Run reproducible multimodal evaluations against approved synthetic references.",
    "Benchmark Results": "Review aggregate benchmark metrics and saved per-image evaluation details.",
    "Model Comparison": "Review strict exact matches and local semantic evaluation.",
    "Evaluation History": "Inspect saved per-image evaluations and expandable question-level results.",
  };

  if (authChecking) {
    return (
      <div className="auth-shell">
        <section className="panel auth-card">
          <StateMessage
            icon="loading"
            title="Checking session"
            message="Verifying VisionLoop AI authentication status…"
          />
        </section>
      </div>
    );
  }

  if (authError) {
    return (
      <div className="auth-shell">
        <section className="panel auth-card">
          <StateMessage
            icon="error"
            title="Authentication service unavailable"
            message={authError}
            action={
              <button className="text-button" onClick={() => void restoreAuthSession()}>
                <RefreshCw size={14} /> Retry
              </button>
            }
          />
        </section>
      </div>
    );
  }

  if (!authUser) {
    return (
      <AuthScreen
        setupRequired={setupRequired}
        onAuthenticated={(user) => {
          setSetupRequired(false);
          setAuthUser(user);
        }}
      />
    );
  }

  return (
    <div className="app-shell">
      <aside className={`sidebar ${mobileMenuOpen ? "sidebar-open" : ""}`}>
        <a className="brand" href="#" onClick={(event) => { event.preventDefault(); navigate("Dashboard"); }}>
          <span className="brand-mark"><span /><span /><span /><span /></span>
          <span className="brand-name">vision<span>loop</span><small>AI STUDIO</small></span>
        </a>
        <div className="workspace-switcher">
          <div className="workspace-avatar">VL</div>
          <div><strong>VisionLoop AI</strong><small>Research workspace</small></div>
          <ChevronRight size={15} />
        </div>
        <div className="nav-label">WORKSPACE</div>
        <nav className="primary-nav">
          {navigation.map(({ label, icon: Icon }) => (
            <button key={label} className={`nav-item ${page === label ? "nav-active" : ""}`} onClick={() => navigate(label)}>
              <Icon size={17} strokeWidth={1.8} /><span>{label}</span>
              {label === "Image Dataset" && <small>{datasetState === "ready" ? records.length : "—"}</small>}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="connection-card auth-user-card">
            <div className="connection-title">
              <ShieldCheck size={15} />
              <span>{authUser.display_name}</span>
              <span className={`status-pill ${authUser.role === "admin" ? "status-approved" : "status-pending"}`}>
                {authUser.role}
              </span>
            </div>
            <p>@{authUser.username}</p>
            <div className="auth-user-actions">
              {authUser.role === "admin" && (
                <button
                  type="button"
                  className="secondary-button eval-export-button"
                  onClick={() => setUserModalOpen(true)}
                >
                  <Users size={13} /> Users
                </button>
              )}
              <button
                type="button"
                className="secondary-button eval-export-button"
                onClick={() => void handleLogout()}
              >
                <LogOut size={13} /> Logout
              </button>
            </div>
          </div>
          <div className="connection-card">
            <div className="connection-title"><Wifi size={15} /><span>API connection</span><i /></div>
            <p>{reportState === "ready" && datasetState === "ready" ? "Backend is responding" : connectionIssue ? "Connection issue" : "Checking backend…"}</p>
            <code>{API_BASE_URL.replace(/^https?:\/\//, "")}</code>
          </div>
          <div className="sidebar-footer"><span className="footer-dot" /> VisionLoop AI <span>v1.0</span></div>
        </div>
      </aside>

      {mobileMenuOpen && <button className="mobile-backdrop" aria-label="Close navigation" onClick={() => setMobileMenuOpen(false)} />}
      <main className="main-area">
        <header className="topbar">
          <button className="mobile-menu-button" aria-label="Open navigation" onClick={() => setMobileMenuOpen(true)}><Menu size={20} /></button>
          <div className="breadcrumb"><span>Workspace</span><ChevronRight size={14} /><strong>{page}</strong></div>
          <div className="topbar-right">
            <span className="live-indicator"><i /> Live data</span>
            <button className="refresh-button" aria-label="Refresh workspace data" onClick={() => { void loadReport(); void loadDataset(); if (page === "Model Comparison") { void loadComparison(); void loadSemanticEvaluation(); } }}><RefreshCw size={15} /><span>Refresh</span></button>
            <span className="user-avatar">VL</span>
          </div>
        </header>
        <div className="content-wrap">
          <div className="page-heading">
            <div><div className="page-kicker"><span className="kicker-line" /> MODEL EVALUATION PLATFORM</div><h1>{page}</h1><p>{pageDescriptions[page]}</p></div>
            {page === "Dashboard" && <button className="outline-button" onClick={() => navigate("Benchmark Results")}><BarChart3 size={15} /> View report</button>}
            {page === "Image Dataset" && <button className="outline-button" onClick={() => document.querySelector<HTMLInputElement>('.file-picker input')?.click()}><Plus size={15} /> Add image</button>}
          </div>
          {renderContent()}
          <footer className="page-footer"><span>VisionLoop AI <i /> Benchmark Studio</span><span>Metrics are sourced from your local backend.</span></footer>
        </div>
      </main>
      {actionMessage && page !== "Image Dataset" && <div className="toast success-toast"><CheckCircle2 size={16} />{actionMessage}<button aria-label="Dismiss" onClick={() => setActionMessage("")}><X size={14} /></button></div>}
      {actionError && page !== "Image Dataset" && <div className="toast error-toast"><AlertCircle size={16} />{actionError}<button aria-label="Dismiss" onClick={() => setActionError("")}><X size={14} /></button></div>}
      {previewRecord && <ImageLightbox record={previewRecord} onClose={() => setPreviewRecord(null)} />}
      {userModalOpen && authUser.role === "admin" && (
        <UserManagementModal
          currentUser={authUser}
          onClose={() => setUserModalOpen(false)}
        />
      )}
    </div>
  );
}

function Outcome({ label, value, total, tone }: { label: string; value: number; total: number; tone: string }) {
  const percentage = total > 0 ? (value / total) * 100 : 0;
  return (
    <div className={`outcome-row outcome-${tone}`}>
      <div className="outcome-label"><span>{label}</span><strong>{value}<small>/{total}</small></strong></div>
      <span className="outcome-track"><span style={{ width: `${percentage}%` }} /></span>
    </div>
  );
}

export default App;
