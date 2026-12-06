import { useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Clock3,
  Eye,
  EyeOff,
  LoaderCircle,
  Pencil,
  Plus,
  RefreshCw,
  Sparkles,
  XCircle,
} from "lucide-react";
import {
  aiVerifySyntheticReference,
  editSyntheticReference,
  generateSyntheticDataset,
  getApprovedSyntheticReferences,
  getSyntheticReviewHistory,
  getSyntheticScene,
  getSyntheticSceneImageUrl,
  getSyntheticScenes,
  reviewSyntheticReference,
} from "./api";
import type {
  AIVerifyReferenceResponse,
  AuthUser,
  SyntheticApprovedReference,
  SyntheticBatchResponse,
  SyntheticImageFamilyId,
  SyntheticQuestion,
  SyntheticReviewHistoryItem,
  SyntheticReviewStatus,
  SyntheticSceneMetadata,
  SyntheticSceneSummary,
} from "./types";

const FAMILY_OPTIONS: Array<{ id: SyntheticImageFamilyId; label: string }> = [
  { id: "industrial_safety", label: "Industrial Safety & Equipment Inspection" },
  { id: "road_traffic_safety", label: "Road Traffic & Driving Safety" },
];

type LoadState = "loading" | "ready" | "error";
type ReviewDecision = "approve" | "reject";
type ReviewTab = "scene" | "audit" | "approved";

function sceneKey(scene: SyntheticSceneSummary) {
  return `${scene.batch_id}/${scene.scene_id}`;
}

function statusLabel(status: SyntheticReviewStatus | "edited") {
  return status[0].toUpperCase() + status.slice(1);
}

function reviewBadgeClass(decision: "approved" | "rejected" | "edited") {
  if (decision === "approved") return "status-approved";
  if (decision === "rejected") return "status-rejected";
  return "status-pending";
}

function ReviewStateMessage({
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
  const Icon = state === "loading" ? LoaderCircle : state === "error" ? AlertCircle : Clock3;
  return (
    <div className={`state-message state-${state}`} role={state === "error" ? "alert" : undefined}>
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

function QuestionReview({
  question,
  scene,
  familyId,
  currentUser,
  onReviewed,
}: {
  question: SyntheticQuestion;
  scene: SyntheticSceneMetadata;
  familyId: SyntheticImageFamilyId;
  currentUser: AuthUser;
  onReviewed: (metadata: SyntheticSceneMetadata) => void;
}) {
  const [notes, setNotes] = useState("");
  const [evidenceChecked, setEvidenceChecked] = useState(false);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [aiVerifying, setAiVerifying] = useState(false);
  const [aiVerifyError, setAiVerifyError] = useState("");
  const [aiVerifyResult, setAiVerifyResult] = useState<AIVerifyReferenceResponse | null>(null);

  const [isEditingRef, setIsEditingRef] = useState(false);
  const [editAnswer, setEditAnswer] = useState(question.reference_answer);
  const [editNotes, setEditNotes] = useState("");
  const [editSubmitting, setEditSubmitting] = useState(false);
  const [editError, setEditError] = useState("");

  const meaningfulNotes = notes.trim().length >= 20 && notes.trim().split(/\s+/).length >= 4;
  const reviewerIsValid = currentUser.username.trim().length >= 2;
  const canReject = reviewerIsValid && meaningfulNotes && !submitting;
  const canApprove = canReject && evidenceChecked;

  async function submitReview(decision: ReviewDecision) {
    if (!reviewerIsValid || !meaningfulNotes || (decision === "approve" && !evidenceChecked)) {
      return;
    }
    setSubmitting(true);
    setError("");
    try {
      const updated = await reviewSyntheticReference(
        scene.batch_id,
        scene.scene_id,
        question.question_id,
        {
          decision,
          reviewer_id: currentUser.username,
          notes: notes.trim(),
          evidence_checked: evidenceChecked,
        },
        familyId,
      );
      setNotes("");
      setEvidenceChecked(false);
      onReviewed(updated);
    } catch (reviewError) {
      setError(reviewError instanceof Error ? reviewError.message : "The review could not be saved.");
    } finally {
      setSubmitting(false);
    }
  }

  async function runAiVerification() {
    if (aiVerifying) return;
    setAiVerifying(true);
    setAiVerifyError("");
    try {
      const result = await aiVerifySyntheticReference(
        scene.batch_id,
        scene.scene_id,
        question.question_id,
        familyId,
      );
      setAiVerifyResult(result);
    } catch (verifyError) {
      setAiVerifyError(
        verifyError instanceof Error ? verifyError.message : "AI verification failed.",
      );
    } finally {
      setAiVerifying(false);
    }
  }

  const canEditReference = currentUser.role === "admin" && question.review_status !== "approved";
  const editAnswerChanged = editAnswer.trim().length > 0 && editAnswer.trim() !== question.reference_answer.trim();
  const editNotesValid = editNotes.trim().length >= 20 && editNotes.trim().split(/\s+/).length >= 4;
  const canSaveEdit = canEditReference && editAnswerChanged && editNotesValid && !editSubmitting;

  async function submitReferenceEdit(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!canSaveEdit) return;
    setEditSubmitting(true);
    setEditError("");
    try {
      const updated = await editSyntheticReference(
        scene.batch_id,
        scene.scene_id,
        question.question_id,
        {
          reference_answer: editAnswer.trim(),
          reviewer_id: currentUser.username,
          notes: editNotes.trim(),
        },
        familyId,
      );
      setIsEditingRef(false);
      setEditNotes("");
      setAiVerifyResult(null);
      onReviewed(updated);
    } catch (saveError) {
      setEditError(
        saveError instanceof Error ? saveError.message : "Reference answer could not be updated.",
      );
    } finally {
      setEditSubmitting(false);
    }
  }

  return (
    <div className="synthetic-question-detail">
      <div className="synthetic-review-question-heading">
        <div>
          <span className="eyebrow">{question.category.replaceAll("_", " ")}</span>
          <h3>{question.question}</h3>
        </div>
        <span className={`status-pill status-${question.review_status}`}>
          {statusLabel(question.review_status)}
        </span>
      </div>

      <div className="synthetic-reference-answer">
        <div className="synthetic-reference-answer-top">
          <span>Reference answer to review</span>
          <div className="synthetic-reference-actions">
            {canEditReference && (
              <button
                type="button"
                className="secondary-button synthetic-ai-verify-button"
                disabled={editSubmitting}
                onClick={() => {
                  setEditAnswer(question.reference_answer);
                  setEditError("");
                  setIsEditingRef((prev) => !prev);
                }}
              >
                <Pencil size={13} /> {isEditingRef ? "Cancel edit" : "Edit Reference Answer"}
              </button>
            )}
            {question.review_status === "pending" && (
              <button
                type="button"
                className="secondary-button synthetic-ai-verify-button"
                disabled={aiVerifying}
                onClick={() => void runAiVerification()}
              >
                {aiVerifying ? (
                  <>
                    <LoaderCircle size={14} className="spin" /> Verifying with Qwen2.5-VL…
                  </>
                ) : (
                  <>
                    <Sparkles size={14} /> AI Verify Reference
                  </>
                )}
              </button>
            )}
          </div>
        </div>
        <strong>{question.reference_answer}</strong>
        {question.review_status === "approved" && (
          <small className="synthetic-edit-locked-note">
            Approved references cannot be edited directly. Reject the reference first to correct it.
          </small>
        )}
        {question.rejection_reason && (
          <small>Latest rejection reason: {question.rejection_reason}</small>
        )}
      </div>

      {isEditingRef && canEditReference && (
        <form className="synthetic-edit-form" onSubmit={(event) => void submitReferenceEdit(event)}>
          <div className="synthetic-section-title">
            <strong>Edit reference answer</strong>
            <span>Resets status to pending for human approval</span>
          </div>
          <label className="synthetic-field">
            <span>Corrected reference answer</span>
            <input
              value={editAnswer}
              onChange={(event) => setEditAnswer(event.target.value)}
              placeholder="Enter corrected reference answer"
              maxLength={1000}
              disabled={editSubmitting}
            />
          </label>
          <label className="synthetic-field">
            <span>Correction notes (at least four words)</span>
            <textarea
              value={editNotes}
              onChange={(event) => setEditNotes(event.target.value)}
              placeholder="Explain why the reference answer was corrected based on visible scene evidence."
              maxLength={1000}
              rows={2}
              disabled={editSubmitting}
            />
          </label>
          {editError && (
            <p className="synthetic-review-error" role="alert">
              {editError}
            </p>
          )}
          <div className="synthetic-review-actions">
            <button type="submit" className="primary-button" disabled={!canSaveEdit}>
              {editSubmitting ? (
                <>
                  <LoaderCircle size={14} className="spin" /> Saving…
                </>
              ) : (
                "Save corrected answer"
              )}
            </button>
            <button
              type="button"
              className="secondary-button"
              disabled={editSubmitting}
              onClick={() => setIsEditingRef(false)}
            >
              Cancel
            </button>
          </div>
        </form>
      )}

      {aiVerifyError && (
        <p className="synthetic-review-error" role="alert">
          {aiVerifyError}
        </p>
      )}

      {aiVerifyResult && (
        <div className="synthetic-ai-verify-card">
          <div className="synthetic-section-title">
            <strong>AI-assisted verification ({aiVerifyResult.provider_model})</strong>
            <span
              className={`status-pill ${
                aiVerifyResult.match_status === "match"
                  ? "status-approved"
                  : aiVerifyResult.match_status === "mismatch"
                    ? "status-rejected"
                    : "status-pending"
              }`}
            >
              {aiVerifyResult.match_status === "match"
                ? "Match"
                : aiVerifyResult.match_status === "mismatch"
                  ? "Mismatch"
                  : "Uncertain"}
            </span>
          </div>
          <div className="synthetic-ai-verify-grid">
            <div>
              <span>AI predicted answer</span>
              <strong>{aiVerifyResult.ai_predicted_answer}</strong>
            </div>
            <div>
              <span>Reference answer</span>
              <strong>{aiVerifyResult.reference_answer}</strong>
            </div>
            <div>
              <span>Confidence</span>
              <strong>{aiVerifyResult.confidence}</strong>
            </div>
            <div>
              <span>Recommendation</span>
              <strong
                className={
                  aiVerifyResult.recommendation === "Approve"
                    ? "status-approved"
                    : aiVerifyResult.recommendation === "Reject"
                      ? "status-rejected"
                      : "status-pending"
                }
              >
                {aiVerifyResult.recommendation}
              </strong>
            </div>
          </div>
          <div className="synthetic-ai-verify-evidence">
            <span>Evidence explanation</span>
            <p>{aiVerifyResult.evidence_explanation}</p>
          </div>
          <small className="synthetic-review-caution">{aiVerifyResult.notice}</small>
        </div>
      )}

      <div className="synthetic-evidence-section">
        <div className="synthetic-section-title">
          <strong>Evidence objects</strong>
          <span>{question.evidence_visibility.length} listed</span>
        </div>
        {question.evidence_visibility.length ? (
          <ul className="synthetic-evidence-list">
            {question.evidence_visibility.map((item) => (
              <li key={item.object_id}>
                <span className="synthetic-evidence-icon">
                  {item.visible ? <Eye size={14} /> : <EyeOff size={14} />}
                </span>
                <span className="synthetic-evidence-name">
                  <strong>{item.object_id}</strong>
                  <small>{item.object_type.replaceAll("_", " ")}</small>
                </span>
                <span className={`synthetic-evidence-state ${item.visible ? "is-visible" : "is-hidden"}`}>
                  {item.visible ? "Visible" : "Not visible"} · {item.present ? "Present" : "Absent"}
                </span>
              </li>
            ))}
          </ul>
        ) : (
          <p className="synthetic-no-evidence">
            No individual evidence objects are recorded; check the image for the claimed absence.
          </p>
        )}
        <small className="synthetic-provenance">
          Image: {question.image_filename} · SHA-256 {question.image_sha256.slice(0, 16)}… · Seed {question.generation_seed}
        </small>
      </div>

      <div className="synthetic-review-form">
        <div className="synthetic-section-title">
          <strong>Human review</strong>
          <span>Signed in as {currentUser.username} ({currentUser.role})</span>
        </div>
        <label className="synthetic-field">
          <span>Review notes (at least four words)</span>
          <textarea
            value={notes}
            onChange={(event) => setNotes(event.target.value)}
            placeholder="Describe what you checked in the image and why the answer is supported or incorrect."
            maxLength={1000}
            rows={3}
          />
        </label>
        <label className="synthetic-evidence-check">
          <input
            type="checkbox"
            checked={evidenceChecked}
            onChange={(event) => setEvidenceChecked(event.target.checked)}
          />
          <span>I inspected the image and checked the listed visual evidence.</span>
        </label>
        {error && <p className="synthetic-review-error" role="alert">{error}</p>}
        <div className="synthetic-review-actions">
          <button
            className="primary-button"
            disabled={!canApprove}
            onClick={() => void submitReview("approve")}
          >
            {submitting ? <LoaderCircle size={15} className="spin" /> : <CheckCircle2 size={15} />}
            Approve reference
          </button>
          <button
            className="secondary-button"
            disabled={!canReject}
            onClick={() => void submitReview("reject")}
          >
            {submitting ? <LoaderCircle size={15} className="spin" /> : <XCircle size={15} />}
            Reject reference
          </button>
        </div>
        <p className="synthetic-review-caution">
          Approval records a reviewer decision; it is not an automatic AI verification or a claim of infallible ground truth.
        </p>
      </div>

      <div className="synthetic-history-section">
        <div className="synthetic-section-title">
          <strong>Review history</strong>
          <span>{question.review_history.length} decisions</span>
        </div>
        {question.review_history.length ? (
          <ol className="synthetic-history-list">
            {question.review_history.map((review, index) => (
              <li key={`${review.reviewed_at}-${index}`}>
                <div className="synthetic-history-meta">
                  <span className={`status-pill ${reviewBadgeClass(review.decision)}`}>
                    {statusLabel(review.decision)}
                  </span>
                  <strong>{review.reviewer_id}</strong>
                  <time dateTime={review.reviewed_at}>
                    {new Date(review.reviewed_at).toLocaleString()}
                  </time>
                </div>
                {review.decision === "edited" && review.previous_reference_answer && review.updated_reference_answer && (
                  <small className="synthetic-edit-diff">
                    Changed: <code>{review.previous_reference_answer}</code> → <code>{review.updated_reference_answer}</code>
                  </small>
                )}
                <p>{review.notes}</p>
                {review.evidence_checked && <small>Evidence check acknowledged</small>}
              </li>
            ))}
          </ol>
        ) : (
          <p className="synthetic-no-evidence">No review decisions have been recorded.</p>
        )}
      </div>
    </div>
  );
}

export default function SyntheticReferenceReview({
  currentUser,
}: {
  currentUser: AuthUser;
}) {
  const [familyId, setFamilyId] = useState<SyntheticImageFamilyId>("industrial_safety");
  const [activeTab, setActiveTab] = useState<ReviewTab>("scene");
  const [scenes, setScenes] = useState<SyntheticSceneSummary[]>([]);
  const [selectedKey, setSelectedKey] = useState("");
  const [sceneListState, setSceneListState] = useState<LoadState>("loading");
  const [sceneListError, setSceneListError] = useState("");
  const [scene, setScene] = useState<SyntheticSceneMetadata | null>(null);
  const [selectedQuestionId, setSelectedQuestionId] = useState("");
  const [sceneState, setSceneState] = useState<LoadState>("loading");
  const [sceneError, setSceneError] = useState("");
  const [imageError, setImageError] = useState(false);
  const sceneRequestId = useRef(0);
  const sceneListRequestId = useRef(0);
  const auditRequestId = useRef(0);
  const approvedRequestId = useRef(0);

  const [auditHistory, setAuditHistory] = useState<SyntheticReviewHistoryItem[]>([]);
  const [auditState, setAuditState] = useState<LoadState>("ready");
  const [auditError, setAuditError] = useState("");

  const [approvedRefs, setApprovedRefs] = useState<SyntheticApprovedReference[]>([]);
  const [approvedState, setApprovedState] = useState<LoadState>("ready");
  const [approvedError, setApprovedError] = useState("");

  const [genCount, setGenCount] = useState("5");
  const [genSeed, setGenSeed] = useState("");
  const [generating, setGenerating] = useState(false);
  const [genError, setGenError] = useState("");
  const [genSuccess, setGenSuccess] = useState<SyntheticBatchResponse | null>(null);

  const selectedSummary = scenes.find((item) => sceneKey(item) === selectedKey) ?? null;
  const selectedQuestion =
    scene?.questions.find((item) => item.question_id === selectedQuestionId)
    ?? scene?.questions[0]
    ?? null;

  async function loadSceneList(preferredSelectionKey?: string, targetFamily = familyId) {
    const requestId = ++sceneListRequestId.current;
    setSceneListState("loading");
    setSceneListError("");
    try {
      const result = await getSyntheticScenes(targetFamily);
      if (requestId !== sceneListRequestId.current) return;
      setScenes(result);
      setSelectedKey((current) => {
        if (
          preferredSelectionKey
          && result.some((item) => sceneKey(item) === preferredSelectionKey)
        ) {
          return preferredSelectionKey;
        }
        return result.some((item) => sceneKey(item) === current)
          ? current
          : result[0]
            ? sceneKey(result[0])
            : "";
      });
      setSceneListState("ready");
    } catch (loadError) {
      if (requestId !== sceneListRequestId.current) return;
      setSceneListError(loadError instanceof Error ? loadError.message : "Synthetic scenes could not be loaded.");
      setSceneListState("error");
    }
  }

  async function handleGenerateDataset(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (generating) return;

    const parsedCount = Number(genCount.trim());
    if (!Number.isInteger(parsedCount) || parsedCount < 1 || parsedCount > 50) {
      setGenError("Number of scenes must be a whole number between 1 and 50.");
      return;
    }

    const trimmedSeed = genSeed.trim();
    let parsedSeed: number | undefined;
    if (trimmedSeed !== "") {
      parsedSeed = Number(trimmedSeed);
      if (!Number.isInteger(parsedSeed) || parsedSeed < 0 || parsedSeed > 2_147_483_647) {
        setGenError("Random seed must be a whole number between 0 and 2,147,483,647.");
        return;
      }
    }

    setGenerating(true);
    setGenError("");
    setGenSuccess(null);
    try {
      const batch = await generateSyntheticDataset(
        parsedSeed !== undefined
          ? { count: parsedCount, seed: parsedSeed }
          : { count: parsedCount },
        familyId,
      );
      setGenSuccess(batch);
      const firstScene = batch.scenes[0]?.metadata;
      const firstKey = firstScene ? `${batch.batch_id}/${firstScene.scene_id}` : undefined;
      await loadSceneList(firstKey, familyId);
      setActiveTab("scene");
    } catch (error) {
      setGenError(
        error instanceof Error ? error.message : "Synthetic dataset generation failed.",
      );
    } finally {
      setGenerating(false);
    }
  }

  async function loadSelectedScene(summary: SyntheticSceneSummary, targetFamily = familyId) {
    const requestId = ++sceneRequestId.current;
    setSceneState("loading");
    setSceneError("");
    setImageError(false);
    try {
      const result = await getSyntheticScene(summary.batch_id, summary.scene_id, targetFamily);
      if (requestId !== sceneRequestId.current) return;
      setScene(result);
      setSelectedQuestionId(result.questions[0]?.question_id ?? "");
      setSceneState("ready");
    } catch (loadError) {
      if (requestId !== sceneRequestId.current) return;
      setSceneError(loadError instanceof Error ? loadError.message : "Scene details could not be loaded.");
      setSceneState("error");
    }
  }

  async function loadAuditHistory(targetFamily = familyId) {
    const requestId = ++auditRequestId.current;
    setAuditState("loading");
    setAuditError("");
    try {
      const items = await getSyntheticReviewHistory(targetFamily);
      if (requestId !== auditRequestId.current) return;
      setAuditHistory(items);
      setAuditState("ready");
    } catch (loadError) {
      if (requestId !== auditRequestId.current) return;
      setAuditError(loadError instanceof Error ? loadError.message : "Review history could not be loaded.");
      setAuditState("error");
    }
  }

  async function loadApprovedReferences(targetFamily = familyId) {
    const requestId = ++approvedRequestId.current;
    setApprovedState("loading");
    setApprovedError("");
    try {
      const items = await getApprovedSyntheticReferences(targetFamily);
      if (requestId !== approvedRequestId.current) return;
      setApprovedRefs(items);
      setApprovedState("ready");
    } catch (loadError) {
      if (requestId !== approvedRequestId.current) return;
      setApprovedError(loadError instanceof Error ? loadError.message : "Approved references could not be loaded.");
      setApprovedState("error");
    }
  }

  function handleFamilyChange(nextFamily: SyntheticImageFamilyId) {
    if (nextFamily === familyId) return;
    sceneRequestId.current += 1;
    sceneListRequestId.current += 1;
    auditRequestId.current += 1;
    approvedRequestId.current += 1;
    setFamilyId(nextFamily);
    setScenes([]);
    setSelectedKey("");
    setScene(null);
    setSelectedQuestionId("");
    setSceneError("");
    setImageError(false);
    setSceneState("loading");
    setGenSuccess(null);
    setGenError("");
    setAuditHistory([]);
    setApprovedRefs([]);
  }

  useEffect(() => {
    void loadSceneList(undefined, familyId);
    if (activeTab === "audit") {
      void loadAuditHistory(familyId);
    } else if (activeTab === "approved") {
      void loadApprovedReferences(familyId);
    }
  }, [familyId]);

  useEffect(() => {
    if (activeTab === "audit") {
      void loadAuditHistory(familyId);
    } else if (activeTab === "approved") {
      void loadApprovedReferences(familyId);
    }
  }, [activeTab]);

  useEffect(() => {
    if (selectedSummary && selectedSummary.image_family_id === familyId) {
      void loadSelectedScene(selectedSummary, familyId);
    } else if (sceneListState !== "loading") {
      setScene(null);
      setSceneError("");
      setSceneState("ready");
    }
  }, [selectedSummary?.batch_id, selectedSummary?.scene_id, selectedSummary?.image_family_id, familyId, sceneListState]);

  function updateAfterReview(updated: SyntheticSceneMetadata) {
    setScene(updated);
    setSelectedQuestionId((current) =>
      updated.questions.some((item) => item.question_id === current)
        ? current
        : updated.questions[0]?.question_id ?? "",
    );
    setScenes((current) =>
      current.map((item) =>
        item.batch_id === updated.batch_id && item.scene_id === updated.scene_id
          ? {
              ...item,
              pending_count: updated.questions.filter((question) => question.review_status === "pending").length,
              approved_count: updated.questions.filter((question) => question.review_status === "approved").length,
              rejected_count: updated.questions.filter((question) => question.review_status === "rejected").length,
            }
          : item,
      ),
    );
    if (activeTab === "audit") {
      void loadAuditHistory();
    } else if (activeTab === "approved") {
      void loadApprovedReferences();
    }
  }

  return (
    <div className="synthetic-review-layout">
      <aside className="panel synthetic-scene-list-panel">
        <label className="synthetic-field synthetic-family-select">
          <span>Image family</span>
          <select
            value={familyId}
            onChange={(event) => handleFamilyChange(event.target.value as SyntheticImageFamilyId)}
          >
            {FAMILY_OPTIONS.map((opt) => (
              <option key={opt.id} value={opt.id}>
                {opt.label}
              </option>
            ))}
          </select>
        </label>

        <form className="synthetic-generate-card" onSubmit={(event) => void handleGenerateDataset(event)}>
          <div className="synthetic-section-title">
            <strong>Generate dataset</strong>
            <span>{familyId === "road_traffic_safety" ? "Road traffic" : "Industrial safety"}</span>
          </div>
          <div className="synthetic-generate-fields">
            <label className="synthetic-field">
              <span>Scenes (1–50)</span>
              <input
                type="number"
                min={1}
                max={50}
                step={1}
                value={genCount}
                onChange={(event) => setGenCount(event.target.value)}
                disabled={generating}
                required
              />
            </label>
            <label className="synthetic-field">
              <span>Seed (optional)</span>
              <input
                type="number"
                min={0}
                max={2147483647}
                step={1}
                value={genSeed}
                onChange={(event) => setGenSeed(event.target.value)}
                placeholder="2026"
                disabled={generating}
              />
            </label>
          </div>
          <button
            type="submit"
            className="primary-button synthetic-generate-button"
            disabled={generating}
          >
            {generating ? (
              <>
                <LoaderCircle size={14} className="spin" /> Generating…
              </>
            ) : (
              <>
                <Plus size={14} /> Generate dataset
              </>
            )}
          </button>
          {genError && (
            <p className="synthetic-review-error" role="alert">
              {genError}
            </p>
          )}
          {genSuccess && (
            <div className="synthetic-generate-success" role="status">
              <strong>
                Created {genSuccess.count} scene{genSuccess.count === 1 ? "" : "s"}
              </strong>
              <small>Batch: {genSuccess.batch_id}</small>
            </div>
          )}
        </form>

        <div className="panel-heading">
          <div>
            <span className="eyebrow">
              {familyId === "road_traffic_safety" ? "ROAD TRAFFIC SAFETY" : "INDUSTRIAL SAFETY"}
            </span>
            <h2>Generated scenes</h2>
          </div>
          <button className="icon-button" aria-label="Refresh scenes" onClick={() => void loadSceneList(undefined, familyId)}>
            <RefreshCw size={15} />
          </button>
        </div>
        {sceneListState === "loading" && (
          <ReviewStateMessage state="loading" title="Loading scenes" message="Reading synthetic scene review status…" />
        )}
        {sceneListState === "error" && (
          <ReviewStateMessage
            state="error"
            title="Scenes unavailable"
            message={sceneListError}
            onRetry={() => void loadSceneList(undefined, familyId)}
          />
        )}
        {sceneListState === "ready" && scenes.length === 0 && (
          <ReviewStateMessage
            state="empty"
            title="No synthetic scenes"
            message={`Generate a ${familyId === "road_traffic_safety" ? "Road Traffic & Driving Safety" : "Industrial Safety"} batch to begin reviewing references.`}
          />
        )}
        {sceneListState === "ready" && scenes.length > 0 && (
          <div className="synthetic-scene-list">
            {scenes.map((item) => (
              <button
                key={sceneKey(item)}
                className={`synthetic-scene-option ${selectedKey === sceneKey(item) ? "is-selected" : ""}`}
                onClick={() => {
                  setSelectedKey(sceneKey(item));
                  setActiveTab("scene");
                }}
              >
                <span className="synthetic-scene-option-title">
                  <strong>{item.scene_id}</strong>
                  <small>Seed {item.seed}</small>
                </span>
                <small className="synthetic-scene-family">{item.image_family_name}</small>
                <span className="synthetic-counts">
                  <span className="status-pending">{item.pending_count} pending</span>
                  <span className="status-approved">{item.approved_count} approved</span>
                  <span className="status-rejected">{item.rejected_count} rejected</span>
                </span>
              </button>
            ))}
          </div>
        )}
      </aside>

      <section className="panel synthetic-review-main-panel">
        <div className="synthetic-view-tabs" role="tablist" aria-label="Synthetic review views">
          <button
            role="tab"
            aria-selected={activeTab === "scene"}
            className={`synthetic-view-tab ${activeTab === "scene" ? "is-active" : ""}`}
            onClick={() => setActiveTab("scene")}
          >
            Scene review
          </button>
          <button
            role="tab"
            aria-selected={activeTab === "audit"}
            className={`synthetic-view-tab ${activeTab === "audit" ? "is-active" : ""}`}
            onClick={() => setActiveTab("audit")}
          >
            Audit trail
          </button>
          <button
            role="tab"
            aria-selected={activeTab === "approved"}
            className={`synthetic-view-tab ${activeTab === "approved" ? "is-active" : ""}`}
            onClick={() => setActiveTab("approved")}
          >
            Approved ground truth
          </button>
        </div>

        {activeTab === "audit" && (
          <div className="synthetic-audit-panel">
            <div className="panel-heading synthetic-main-heading">
              <div>
                <span className="eyebrow">AUDIT TRAIL</span>
                <h2>Synthetic reference review history</h2>
                <p>Chronological record of human approval and rejection decisions across all Industrial Safety scenes.</p>
              </div>
              <button className="icon-button" aria-label="Refresh audit trail" onClick={() => void loadAuditHistory()}>
                <RefreshCw size={15} />
              </button>
            </div>
            {auditState === "loading" && (
              <ReviewStateMessage state="loading" title="Loading audit trail" message="Fetching review history…" />
            )}
            {auditState === "error" && (
              <ReviewStateMessage state="error" title="Audit trail unavailable" message={auditError} onRetry={() => void loadAuditHistory()} />
            )}
            {auditState === "ready" && auditHistory.length === 0 && (
              <ReviewStateMessage state="empty" title="No review decisions recorded" message="Submit an approval or rejection on any scene question to create an audit entry." />
            )}
            {auditState === "ready" && auditHistory.length > 0 && (
              <ol className="synthetic-history-list">
                {auditHistory.map((item, index) => (
                  <li key={`${item.question_id}-${item.review.reviewed_at}-${index}`}>
                    <div className="synthetic-history-meta">
                      <span className={`status-pill ${reviewBadgeClass(item.review.decision)}`}>
                        {statusLabel(item.review.decision)}
                      </span>
                      <strong>{item.review.reviewer_id}</strong>
                      <span className="synthetic-audit-target">
                        {item.scene_id} · {item.question_id}
                      </span>
                      <time dateTime={item.review.reviewed_at}>
                        {new Date(item.review.reviewed_at).toLocaleString()}
                      </time>
                    </div>
                    <p className="synthetic-audit-question">
                      <strong>{item.question}</strong> → Answer: <code>{item.reference_answer}</code>
                    </p>
                    <p>{item.review.notes}</p>
                    <small>
                      Batch {item.batch_id} · {item.review.evidence_checked ? "Evidence check confirmed" : "Evidence check not confirmed"}
                    </small>
                  </li>
                ))}
              </ol>
            )}
          </div>
        )}

        {activeTab === "approved" && (
          <div className="synthetic-approved-panel">
            <div className="panel-heading synthetic-main-heading">
              <div>
                <span className="eyebrow">APPROVED GROUND TRUTH</span>
                <h2>Approved synthetic references</h2>
                <p>Only references whose latest human review decision is approved with evidence confirmation appear here. Pending and rejected references are excluded.</p>
              </div>
              <button className="icon-button" aria-label="Refresh approved references" onClick={() => void loadApprovedReferences()}>
                <RefreshCw size={15} />
              </button>
            </div>
            {approvedState === "loading" && (
              <ReviewStateMessage state="loading" title="Loading approved references" message="Filtering for human-approved ground truth…" />
            )}
            {approvedState === "error" && (
              <ReviewStateMessage state="error" title="Approved references unavailable" message={approvedError} onRetry={() => void loadApprovedReferences()} />
            )}
            {approvedState === "ready" && approvedRefs.length === 0 && (
              <ReviewStateMessage state="empty" title="No approved references yet" message="Pending and rejected references are never returned as approved ground truth." />
            )}
            {approvedState === "ready" && approvedRefs.length > 0 && (
              <ul className="synthetic-approved-list">
                {approvedRefs.map((item) => {
                  const latestReview = item.question.review_history[item.question.review_history.length - 1];
                  return (
                    <li key={`${item.batch_id}/${item.scene_id}/${item.question.question_id}`} className="synthetic-approved-card">
                      <div className="synthetic-history-meta">
                        <span className="status-pill status-approved">Approved</span>
                        <strong>{item.scene_id}</strong>
                        <span className="synthetic-audit-target">{item.question.question_id}</span>
                        {latestReview && (
                          <time dateTime={latestReview.reviewed_at}>
                            Reviewed by {latestReview.reviewer_id} · {new Date(latestReview.reviewed_at).toLocaleString()}
                          </time>
                        )}
                      </div>
                      <p className="synthetic-audit-question">
                        <strong>{item.question.question}</strong> → Answer: <code>{item.question.reference_answer}</code>
                      </p>
                      <small>
                        {item.image_family_name} · Seed {item.question.generation_seed} · SHA-256 {item.question.image_sha256.slice(0, 16)}…
                      </small>
                    </li>
                  );
                })}
              </ul>
            )}
          </div>
        )}

        {activeTab === "scene" && sceneState === "loading" && (
          <ReviewStateMessage state="loading" title="Loading scene" message="Fetching image and reference provenance…" />
        )}
        {activeTab === "scene" && sceneState === "error" && (
          <ReviewStateMessage
            state="error"
            title="Scene unavailable"
            message={sceneError}
            onRetry={() => selectedSummary && void loadSelectedScene(selectedSummary)}
          />
        )}
        {activeTab === "scene" && sceneState === "ready" && !selectedSummary && sceneListState === "ready" && scenes.length === 0 && (
          <ReviewStateMessage state="empty" title="Ready for review" message="Synthetic scenes will appear here after generation." />
        )}
        {activeTab === "scene" && sceneState === "ready" && selectedSummary && scene && (
          <>
            <div className="panel-heading synthetic-main-heading">
              <div>
                <span className="eyebrow">{scene.image_family_name}</span>
                <h2>{scene.application_scenario}</h2>
                <p>{scene.safety_context}</p>
              </div>
              <span className="synthetic-scene-type">{scene.scene_type.replaceAll("_", " ")}</span>
            </div>
            <div className="synthetic-review-workspace">
              <div className="synthetic-image-column">
                {!imageError ? (
                  <img
                    className="synthetic-review-image"
                    src={getSyntheticSceneImageUrl(scene.batch_id, scene.scene_id, familyId)}
                    alt={`Synthetic ${familyId.replaceAll("_", " ")} scene ${scene.scene_id}`}
                    onError={() => setImageError(true)}
                  />
                ) : (
                  <ReviewStateMessage
                    state="error"
                    title="Image unavailable"
                    message={`Could not load ${scene.image_filename}. Check the backend image endpoint and retry the scene.`}
                    onRetry={() => void loadSelectedScene(selectedSummary)}
                  />
                )}
                <div className="synthetic-image-caption">
                  <span>{scene.image_filename}</span>
                  <span>SHA-256 {scene.image_sha256.slice(0, 16)}…</span>
                </div>
                <div className="synthetic-provenance-card">
                  <span>Scene provenance</span>
                  <strong>{scene.scene_id} · seed {scene.seed}</strong>
                  <small>{scene.image_width} × {scene.image_height}px · {scene.questions.length} questions</small>
                </div>
              </div>

              <div className="synthetic-question-column">
                <div className="synthetic-question-picker" aria-label="Questions to review">
                  {scene.questions.map((question) => (
                    <button
                      key={question.question_id}
                      className={`synthetic-question-option ${selectedQuestion?.question_id === question.question_id ? "is-selected" : ""}`}
                      onClick={() => setSelectedQuestionId(question.question_id)}
                    >
                      <span>{question.question}</span>
                      <small className={`status-pill status-${question.review_status}`}>
                        {statusLabel(question.review_status)}
                      </small>
                    </button>
                  ))}
                </div>
                {selectedQuestion ? (
                  <QuestionReview
                    key={`${familyId}/${scene.batch_id}/${scene.scene_id}/${selectedQuestion.question_id}`}
                    question={selectedQuestion}
                    scene={scene}
                    familyId={familyId}
                    currentUser={currentUser}
                    onReviewed={updateAfterReview}
                  />
                ) : (
                  <ReviewStateMessage state="empty" title="No questions" message="This scene contains no reference questions." />
                )}
              </div>
            </div>
          </>
        )}
      </section>
    </div>
  );
}
