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
  Menu,
  Plus,
  RefreshCw,
  Save,
  Search,
  ShieldCheck,
  Sparkles,
  Trophy,
  Upload,
  Wifi,
  X,
  Zap,
} from "lucide-react";
import {
  API_BASE_URL,
  autoAnalyzeImage,
  evaluateDatasetRecord,
  getBenchmarkReport,
  getDataset,
  getEvaluations,
  saveDatasetRecord,
  updateReferenceAnswers,
  verifyReferenceAnswers,
} from "./api";
import type {
  AutoAnalyzeResult,
  BenchmarkReport,
  DatasetRecord,
  EvaluationResult,
} from "./types";

type Page = "Dashboard" | "Image Dataset" | "Benchmark Results" | "Model Comparison" | "Evaluation History";
type LoadState = "loading" | "ready" | "error";

const navigation: Array<{ label: Page; icon: typeof LayoutDashboard }> = [
  { label: "Dashboard", icon: LayoutDashboard },
  { label: "Image Dataset", icon: Database },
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
    hour: "numeric",
    minute: "2-digit",
  });
}

function getErrorMessage(error: unknown) {
  return error instanceof Error ? error.message : "Something went wrong. Please try again.";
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
  suffix = "%",
  max = 100,
}: {
  label: string;
  base: number;
  lora: number;
  suffix?: string;
  max?: number;
}) {
  return (
    <div className="comparison-row">
      <div className="comparison-title">
        <span>{label}</span>
        <span className="comparison-numbers">
          <b>{base.toFixed(1)}{suffix}</b>
          <b>{lora.toFixed(1)}{suffix}</b>
        </span>
      </div>
      <div className="dual-bars">
        <span className="bar-track"><span className="bar-fill base-fill" style={{ width: `${Math.min((base / max) * 100, 100)}%` }} /></span>
        <span className="bar-track"><span className="bar-fill lora-fill" style={{ width: `${Math.min((lora / max) * 100, 100)}%` }} /></span>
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
  const [records, setRecords] = useState<DatasetRecord[]>([]);
  const [datasetState, setDatasetState] = useState<LoadState>("loading");
  const [datasetError, setDatasetError] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [answerDrafts, setAnswerDrafts] = useState<Record<string, string>>({});
  const [evaluations, setEvaluations] = useState<EvaluationResult[]>([]);
  const [historyState, setHistoryState] = useState<LoadState>("loading");
  const [historyError, setHistoryError] = useState("");
  const [searchText, setSearchText] = useState("");
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [analysis, setAnalysis] = useState<AutoAnalyzeResult | null>(null);
  const [analysisError, setAnalysisError] = useState("");
  const [busyAction, setBusyAction] = useState("");
  const [actionMessage, setActionMessage] = useState("");
  const [actionError, setActionError] = useState("");

  const selectedRecord = records.find((record) => record.image_id === selectedId) ?? null;
  const connectionIssue = reportState === "error" || datasetState === "error";
  const filteredRecords = useMemo(
    () => records.filter((record) => record.image_filename.toLowerCase().includes(searchText.toLowerCase())),
    [records, searchText],
  );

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

  useEffect(() => {
    void loadReport();
    void loadDataset();
  }, []);

  useEffect(() => {
    if (page !== "Evaluation History" || datasetState !== "ready") return;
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
      selectedRecord.questions.map((question) => [question.category, question.reference_answer]),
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

  async function handleAnalyze() {
    if (!imageFile) {
      setAnalysisError("Choose an image before starting analysis.");
      return;
    }
    setBusyAction("analyze");
    setAnalysisError("");
    setAnalysis(null);
    try {
      setAnalysis(await autoAnalyzeImage(imageFile));
    } catch (error) {
      setAnalysisError(getErrorMessage(error));
    } finally {
      setBusyAction("");
    }
  }

  async function handleSaveAnalysis() {
    if (!imageFile || !analysis) return;
    await runAction("save-analysis", async () => {
      const saved = await saveDatasetRecord(imageFile, analysis);
      setRecords((current) => [saved, ...current]);
      setSelectedId(saved.image_id);
      setAnalysis(null);
      setImageFile(null);
      setActionMessage("Image analysis added to the dataset.");
    });
  }

  async function handleSaveReferences() {
    if (!selectedRecord) return;
    const answers = selectedRecord.questions
      .filter((question) => answerDrafts[question.category]?.trim())
      .map((question) => ({
        category: question.category,
        reference_answer: answerDrafts[question.category].trim(),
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
      (question) => answerDrafts[question.category]?.trim(),
    );
    if (!allAnswered) {
      setActionError("Every category needs a reference answer before verification.");
      return;
    }
    const draftsChanged = selectedRecord.questions.some(
      (question) => answerDrafts[question.category].trim() !== question.reference_answer,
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

  async function handleEvaluate() {
    if (!selectedRecord) return;
    await runAction("evaluate", async () => {
      const result = await evaluateDatasetRecord(selectedRecord.image_id);
      setEvaluations((current) => [result, ...current.filter((item) => item.evaluation_id !== result.evaluation_id)]);
      navigate("Evaluation History");
      setActionMessage(`Evaluation completed with ${result.overall_accuracy.toFixed(1)}% accuracy.`);
    });
  }

  function renderDashboard() {
    if (reportState === "loading") {
      return <StateMessage icon="loading" title="Loading benchmark report" message="Connecting to the VisionLoop benchmark API…" />;
    }
    if (reportState === "error") {
      return (
        <StateMessage
          icon="error"
          title="Benchmark report unavailable"
          message={reportError}
          action={<button className="text-button" onClick={() => void loadReport()}><RefreshCw size={14} /> Retry connection</button>}
        />
      );
    }
    if (!report || report.dataset_size === 0) {
      return <StateMessage icon="empty" title="No benchmark data yet" message="Add the benchmark report to the backend data folder to populate this dashboard." />;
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
      </>
    );
  }

  function renderBenchmarkResults() {
    if (reportState === "loading") return <StateMessage icon="loading" title="Loading results" message="Fetching the benchmark report…" />;
    if (reportState === "error") return <StateMessage icon="error" title="Results unavailable" message={reportError} action={<button className="text-button" onClick={() => void loadReport()}><RefreshCw size={14} /> Retry</button>} />;
    if (!report || report.dataset_size === 0) return <StateMessage icon="empty" title="No benchmark results" message="There is no benchmark report available yet." />;
    const results = report.results;
    return (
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
              <div><span>Average token F1</span><strong>{results.base_average_token_f1.toFixed(1)}%</strong><strong>{results.lora_average_token_f1.toFixed(1)}%</strong></div>
              <div><span>Exact matches</span><strong>{results.base_exact_matches}</strong><strong>{results.lora_exact_matches}</strong></div>
              <div><span>First-token confidence</span><strong>{results.base_average_first_token_confidence.toFixed(4)}%</strong><strong>{results.lora_average_first_token_confidence.toFixed(4)}%</strong></div>
            </div>
          </article>
          <article className="panel results-outcomes">
            <div className="panel-heading"><div><span className="eyebrow">OUTPUT CHANGES</span><h2>Per-image outcomes</h2></div></div>
            <Outcome label="Identical final outputs" value={results.identical_final_outputs} total={report.dataset_size} tone="cyan" />
            <Outcome label="Improved outputs" value={results.improved_outputs} total={report.dataset_size} tone="green" />
            <Outcome label="Unchanged outputs" value={results.unchanged_outputs} total={report.dataset_size} tone="violet" />
            <Outcome label="Declined outputs" value={results.declined_outputs} total={report.dataset_size} tone="amber" />
            <div className="token-change"><span>Top-token changes</span><strong>{results.top_token_changes}</strong></div>
          </article>
        </div>
      </>
    );
  }

  function renderModelComparison() {
    if (reportState === "loading") return <StateMessage icon="loading" title="Loading comparison" message="Fetching the benchmark report…" />;
    if (reportState === "error") return <StateMessage icon="error" title="Comparison unavailable" message={reportError} action={<button className="text-button" onClick={() => void loadReport()}><RefreshCw size={14} /> Retry</button>} />;
    if (!report || report.dataset_size === 0) return <StateMessage icon="empty" title="No comparison data" message="A benchmark report is needed to compare model outputs." />;
    const results = report.results;
    return (
      <>
        <BenchmarkNotice count={report.dataset_size} />
        <div className="comparison-page-grid">
          <article className="panel comparison-detail">
            <div className="panel-heading">
              <div><span className="eyebrow">QUALITY METRICS</span><h2>Base vs fine-tuned model</h2></div>
              <span className="panel-icon"><GitCompareArrows size={18} /></span>
            </div>
            <div className="legend"><span><i className="legend-dot base-dot" /> Base Qwen</span><span><i className="legend-dot lora-dot" /> LoRA Qwen</span></div>
            <ComparisonRow label="Average token F1" base={results.base_average_token_f1} lora={results.lora_average_token_f1} />
            <ComparisonRow label="First-token confidence" base={results.base_average_first_token_confidence} lora={results.lora_average_first_token_confidence} />
            <div className="chart-axis"><span>0%</span><span>25%</span><span>50%</span><span>75%</span><span>100%</span></div>
          </article>
          <article className="panel comparison-notes">
            <div className="panel-heading"><div><span className="eyebrow">OBSERVATIONS</span><h2>What this report says</h2></div><Sparkles size={18} className="muted-icon" /></div>
            <div className="observation-row"><span>Average token F1 change</span><strong>{(results.lora_average_token_f1 - results.base_average_token_f1).toFixed(1)} pts</strong></div>
            <div className="observation-row"><span>Exact matches · Base</span><strong>{results.base_exact_matches}</strong></div>
            <div className="observation-row"><span>Exact matches · LoRA</span><strong>{results.lora_exact_matches}</strong></div>
            <div className="observation-row"><span>Identical final outputs</span><strong>{results.identical_final_outputs} / {report.dataset_size}</strong></div>
            <p className="note-copy">Metrics are reproduced from the supplied report. This comparison alone is not evidence that fine-tuning improves performance beyond this sample.</p>
          </article>
        </div>
      </>
    );
  }

  function renderDataset() {
    return (
      <>
        <section className="upload-panel panel">
          <div className="upload-copy">
            <span className="eyebrow">EXPAND YOUR EVALUATION SET</span>
            <h2>Analyze a new image</h2>
            <p>Run image analysis, review the generated answers, then save the record to your dataset.</p>
          </div>
          <div className="upload-controls">
            <label className="file-picker">
              <Upload size={17} />
              <span>{imageFile ? imageFile.name : "Choose image"}</span>
              <input type="file" accept=".jpg,.jpeg,.png,.webp,image/jpeg,image/png,image/webp" onChange={(event) => {
                setImageFile(event.target.files?.[0] ?? null);
                setAnalysis(null);
                setAnalysisError("");
              }} />
            </label>
            <button className="primary-button" disabled={!imageFile || !!busyAction} onClick={() => void handleAnalyze()}>
              {busyAction === "analyze" ? <LoaderCircle size={16} className="spin" /> : <Sparkles size={16} />}
              {busyAction === "analyze" ? "Analyzing…" : "Analyze image"}
            </button>
          </div>
          {analysisError && <p className="inline-error full-row">{analysisError}</p>}
        </section>

        {analysis && (
          <section className="panel analysis-preview">
            <div className="panel-heading"><div><span className="eyebrow">ANALYSIS PREVIEW</span><h2>Review before saving</h2></div><button className="icon-button" aria-label="Dismiss analysis" onClick={() => setAnalysis(null)}><X size={16} /></button></div>
            <p className="analysis-description">{analysis.image_description}</p>
            <div className="analysis-answers">
              {analysis.answers.map((answer) => <div key={answer.category}><span>{answer.category}</span><p>{answer.answer}</p></div>)}
            </div>
            <button className="primary-button" disabled={!!busyAction} onClick={() => void handleSaveAnalysis()}>
              {busyAction === "save-analysis" ? <LoaderCircle size={16} className="spin" /> : <Plus size={16} />}
              Save to image dataset
            </button>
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
            <label className="search-field"><Search size={16} /><input placeholder="Search images…" value={searchText} onChange={(event) => setSearchText(event.target.value)} /><kbd>⌘ K</kbd></label>
            {datasetState === "loading" ? <StateMessage icon="loading" title="Loading dataset" message="Reading saved image records…" /> :
              datasetState === "error" ? <StateMessage icon="error" title="Dataset unavailable" message={datasetError} action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>} /> :
                filteredRecords.length === 0 ? <StateMessage icon="empty" title={records.length ? "No matching images" : "Your dataset is empty"} message={records.length ? "Try a different search term." : "Analyze an image above to create your first dataset record."} /> :
                  <div className="record-list">
                    {filteredRecords.map((record) => {
                      const verified = record.questions.filter((question) => question.verification_status === "verified").length;
                      return (
                        <button className={`record-item ${record.image_id === selectedId ? "selected" : ""}`} key={record.image_id} onClick={() => setSelectedId(record.image_id)}>
                          <span className="record-thumb"><FileImage size={20} /></span>
                          <span className="record-copy"><strong>{record.image_filename || "Untitled image"}</strong><small>{formatDate(record.created_at)}</small><small>{verified}/{record.questions.length} verified</small></span>
                          <ChevronRight size={15} className="record-chevron" />
                        </button>
                      );
                    })}
                  </div>}
          </article>

          <article className="panel record-detail-panel">
            {selectedRecord ? (
              <>
                <div className="panel-heading detail-heading">
                  <div><span className="eyebrow">IMAGE RECORD</span><h2>{selectedRecord.image_filename}</h2></div>
                  <span className={`status-pill ${selectedRecord.questions.every((question) => question.verification_status === "verified") ? "status-verified" : "status-pending"}`}>
                    {selectedRecord.questions.every((question) => question.verification_status === "verified") ? <CheckCircle2 size={13} /> : <Clock3 size={13} />}
                    {selectedRecord.questions.every((question) => question.verification_status === "verified") ? "Verified" : "Pending review"}
                  </span>
                </div>
                <p className="record-description">{selectedRecord.image_description}</p>
                <div className="question-list">
                  {selectedRecord.questions.map((question, index) => (
                    <div className="question-card" key={`${question.category}-${index}`}>
                      <div className="question-meta"><span>{question.category}</span><span className={question.verification_status === "verified" ? "verified-text" : "pending-text"}>{question.verification_status}</span></div>
                      <p className="question-prompt">{question.question}</p>
                      <div className="answer-pair"><span>AI answer</span><p>{question.ai_answer}</p></div>
                      <label className="reference-field"><span>Reference answer</span><textarea rows={2} value={answerDrafts[question.category] ?? ""} placeholder="Add a verified reference…" onChange={(event) => setAnswerDrafts((current) => ({ ...current, [question.category]: event.target.value }))} /></label>
                    </div>
                  ))}
                </div>
                <div className="record-actions">
                  <button className="secondary-button" disabled={!!busyAction} onClick={() => void handleSaveReferences()}>
                    {busyAction === "save-references" ? <LoaderCircle size={15} className="spin" /> : <Save size={15} />} Save references
                  </button>
                  <button className="secondary-button" disabled={!!busyAction} onClick={() => void handleVerify()}>
                    {busyAction === "verify" ? <LoaderCircle size={15} className="spin" /> : <Check size={15} />} Verify all
                  </button>
                  <button className="primary-button" disabled={!!busyAction || !selectedRecord.questions.every((question) => question.verification_status === "verified")} onClick={() => void handleEvaluate()}>
                    {busyAction === "evaluate" ? <LoaderCircle size={15} className="spin" /> : <Zap size={15} />} Evaluate
                  </button>
                </div>
                <p className="action-hint">Evaluations require verified reference answers for every question.</p>
              </>
            ) : <StateMessage icon={datasetState === "loading" ? "loading" : "empty"} title="Select an image" message="Choose a saved record to review answers and evaluation status." />}
          </article>
        </section>
      </>
    );
  }

  function renderHistory() {
    if (datasetState === "loading" || historyState === "loading") return <StateMessage icon="loading" title="Loading evaluation history" message="Collecting saved evaluations for your dataset…" />;
    if (datasetState === "error") return <StateMessage icon="error" title="Dataset unavailable" message={datasetError} action={<button className="text-button" onClick={() => void loadDataset()}><RefreshCw size={14} /> Retry</button>} />;
    if (historyState === "error") return <StateMessage icon="error" title="History unavailable" message={historyError} />;
    if (evaluations.length === 0) return <StateMessage icon="empty" title="No evaluations yet" message="Verified image evaluations will appear here after you run one from the Image Dataset." />;
    return (
      <div className="history-list">
        {evaluations.map((evaluation) => {
          const record = records.find((item) => item.image_id === evaluation.image_id);
          return (
            <article className="panel history-card" key={evaluation.evaluation_id}>
              <div className="history-score"><strong>{evaluation.overall_accuracy.toFixed(0)}<small>%</small></strong><span>accuracy</span></div>
              <div className="history-main"><span className="eyebrow">{record?.image_filename ?? "Dataset image"}</span><h3>{evaluation.evaluated_model_name ?? "VisionLoop AI"}</h3><div className="history-meta"><span><Clock3 size={13} />{formatTimestamp(evaluation.evaluated_at)}</span><span>{evaluation.correct_count} correct · {evaluation.incorrect_count} incorrect</span></div></div>
              <button className="icon-button" aria-label="Open image record" onClick={() => { if (record) { setSelectedId(record.image_id); navigate("Image Dataset"); } }}><ArrowRight size={16} /></button>
            </article>
          );
        })}
      </div>
    );
  }

  function renderContent() {
    if (page === "Dashboard") return renderDashboard();
    if (page === "Image Dataset") return renderDataset();
    if (page === "Benchmark Results") return renderBenchmarkResults();
    if (page === "Model Comparison") return renderModelComparison();
    return renderHistory();
  }

  const pageDescriptions: Record<Page, string> = {
    Dashboard: "A clear view of your model benchmark and image evaluation workspace.",
    "Image Dataset": "Review image records, add reference answers, and run evaluations.",
    "Benchmark Results": "Explore the benchmark report exactly as supplied.",
    "Model Comparison": "Compare Base Qwen and LoRA Qwen across the available sample.",
    "Evaluation History": "Track saved evaluations for verified image records.",
  };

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
            <button className="refresh-button" aria-label="Refresh benchmark report" onClick={() => { void loadReport(); void loadDataset(); }}><RefreshCw size={15} /><span>Refresh</span></button>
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
