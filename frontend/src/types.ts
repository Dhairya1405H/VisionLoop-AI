export type BenchmarkReport = {
  project: string;
  benchmark_type: string;
  dataset_size: number;
  results: {
    base_average_token_f1: number;
    lora_average_token_f1: number;
    base_exact_matches: number;
    lora_exact_matches: number;
    identical_final_outputs: number;
    improved_outputs: number;
    unchanged_outputs: number;
    declined_outputs: number;
    top_token_changes: number;
    base_average_first_token_confidence: number;
    lora_average_first_token_confidence: number;
  };
};

export type BenchmarkComparisonResponse = {
  exact_match_method: "normalized_exact_match";
  exact_match_description: string;
  total_questions: number;
  base_exact_matches: number;
  lora_exact_matches: number;
  comparisons: Array<{
    question: string;
    reference_answer: string;
    base_prediction: string;
    base_exact_match: boolean;
    lora_prediction: string;
    lora_exact_match: boolean;
  }>;
};

export type SemanticClassification = "CORRECT" | "PARTIAL" | "INCORRECT";

export type SemanticModelSummary = {
  scored_question_count: number;
  excluded_question_count: number;
  correct_count: number;
  partial_count: number;
  incorrect_count: number;
};

export type SyntheticReviewStatus = "pending" | "approved" | "rejected";

export type SyntheticReferenceReview = {
  reviewer_id: string;
  reviewed_at: string;
  decision: "approved" | "rejected" | "edited";
  notes: string;
  evidence_checked: boolean;
  rejection_reason: string | null;
  previous_reference_answer?: string | null;
  updated_reference_answer?: string | null;
};

export type SyntheticReferenceEditRequest = {
  reference_answer: string;
  reviewer_id: string;
  notes: string;
};

export type SyntheticEvidenceVisibility = {
  object_id: string;
  object_type: string;
  present: boolean;
  visible: boolean;
};

export type SyntheticImageFamilyId = "industrial_safety" | "road_traffic_safety";

export type SyntheticQuestion = {
  question_id: string;
  category:
    | "workers"
    | "personal_protective_equipment"
    | "fire_safety"
    | "hazards"
    | "vehicles"
    | "pedestrians"
    | "traffic_signals"
    | "road_signs"
    | "lane_markings"
    | "road_hazards";
  question: string;
  reference_answer: string;
  evidence_object_ids: string[];
  evidence_visibility: SyntheticEvidenceVisibility[];
  image_filename: string;
  image_sha256: string;
  generation_seed: number;
  scene_id: string;
  review_status: SyntheticReviewStatus;
  rejection_reason: string | null;
  review_history: SyntheticReferenceReview[];
};

export type SyntheticSceneSummary = {
  batch_id: string;
  scene_id: string;
  image_family_id: string;
  image_family_name: string;
  application_scenario: string;
  scene_type: string;
  safety_context: string;
  image_filename: string;
  seed: number;
  question_count: number;
  pending_count: number;
  approved_count: number;
  rejected_count: number;
};

export type SyntheticSceneMetadata = {
  schema_version: 2;
  generator: string;
  batch_id: string;
  scene_id: string;
  image_family_id: string;
  image_family_name: string;
  application_scenario: string;
  scene_type: string;
  safety_context: string;
  seed: number;
  scene_index: number;
  image_filename: string;
  image_sha256: string;
  image_width: number;
  image_height: number;
  workers?: Array<{
    object_id: string;
    position: string;
    wears_helmet: boolean;
    wears_safety_vest: boolean;
    visible: boolean;
  }>;
  fire_extinguishers?: Array<{
    object_id: string;
    position: string;
    visible: boolean;
  }>;
  hazards?: Array<{
    object_id: string;
    hazard_type: string;
    position: string;
    visible: boolean;
  }>;
  questions: SyntheticQuestion[];
};

export type SyntheticReviewRequest = {
  decision: "approve" | "reject";
  reviewer_id: string;
  notes: string;
  evidence_checked: boolean;
};

export type SyntheticReviewHistoryItem = {
  batch_id: string;
  scene_id: string;
  question_id: string;
  question: string;
  reference_answer: string;
  review: SyntheticReferenceReview;
};

export type SyntheticApprovedReference = {
  batch_id: string;
  scene_id: string;
  image_family_name: string;
  application_scenario: string;
  image_url: string;
  question: SyntheticQuestion;
};

export type ImageFamilyDefinition = {
  family_id: string;
  image_family_name: string;
  application_scenario: string;
  scene_type: string;
  safety_context: string;
};

export type ModelAdapterStatus = {
  model_id: string;
  model_name: string;
  provider: string;
  provider_model: string;
  available: boolean;
  error: string | null;
  capabilities: string[];
};

export type SyntheticEvaluationVerdict = "CORRECT" | "PARTIAL" | "INCORRECT" | "ERROR";

export type QuestionModelAnswer = {
  model_id: string;
  model_name: string;
  provider: string;
  provider_model: string;
  inference_status: "ok" | "error" | "unavailable";
  predicted_answer: string | null;
  error_message: string | null;
  exact_match: boolean;
  normalized_match: boolean;
  semantic_score: number | null;
  semantic_verdict: "CORRECT" | "PARTIAL" | "INCORRECT" | null;
  semantic_explanation: string | null;
  verdict: SyntheticEvaluationVerdict;
  answered_at: string;
};

export type QuestionModelComparison = {
  batch_id: string;
  scene_id: string;
  question_id: string;
  category: string;
  question: string;
  reference_answer: string;
  image_url: string;
  model_results: Record<string, QuestionModelAnswer>;
};

export type CategoryAccuracyBreakdown = {
  category: string;
  total: number;
  answered_count: number;
  exact_match_count: number;
  exact_accuracy: number;
  normalized_match_count: number;
  normalized_accuracy: number;
  correct_count: number;
  partial_count: number;
  incorrect_count: number;
  error_count: number;
};

export type ErrorAnalysisItem = {
  batch_id: string;
  scene_id: string;
  question_id: string;
  category: string;
  question: string;
  reference_answer: string;
  predicted_answer: string | null;
  verdict: SyntheticEvaluationVerdict;
  error_reason: string;
};

export type ModelEvaluationSummary = {
  model_id: string;
  model_name: string;
  provider: string;
  provider_model: string;
  status: "completed" | "partial" | "failed" | "unavailable";
  error: string | null;
  total_questions: number;
  answered_count: number;
  error_count: number;
  exact_match_count: number;
  exact_accuracy: number;
  normalized_match_count: number;
  normalized_accuracy: number;
  semantic_average_score: number | null;
  correct_count: number;
  partial_count: number;
  incorrect_count: number;
  per_category: CategoryAccuracyBreakdown[];
  error_analysis: ErrorAnalysisItem[];
};

export type SyntheticEvaluationConfig = {
  model_ids: string[];
  batch_ids: string[];
  include_semantic_scoring: boolean;
  semantic_evaluator_model: string | null;
  approved_reference_count: number;
  scene_count: number;
};

export type SyntheticEvaluationRun = {
  run_id: string;
  created_at: string;
  dataset_family: SyntheticImageFamilyId;
  configuration: SyntheticEvaluationConfig;
  semantic_judging_status: "completed" | "skipped" | "unavailable" | "error";
  semantic_judging_note: string;
  model_summaries: ModelEvaluationSummary[];
  question_comparisons: QuestionModelComparison[];
};

export type SyntheticEvaluationRunSummary = {
  run_id: string;
  created_at: string;
  dataset_family: SyntheticImageFamilyId;
  model_ids: string[];
  batch_ids: string[];
  approved_reference_count: number;
  scene_count: number;
  semantic_judging_status: "completed" | "skipped" | "unavailable" | "error";
  model_accuracies: Record<string, number>;
};

export type SyntheticEvaluationRunRequest = {
  dataset_family?: SyntheticImageFamilyId;
  model_ids: string[];
  batch_ids?: string[];
  include_semantic_scoring: boolean;
};

export type AIVerifyReferenceResponse = {
  batch_id: string;
  scene_id: string;
  question_id: string;
  model_id: string;
  provider_model: string;
  ai_predicted_answer: string;
  reference_answer: string;
  exact_match: boolean;
  normalized_match: boolean;
  match_status: "match" | "mismatch" | "uncertain";
  evidence_explanation: string;
  confidence: string;
  recommendation: "Approve" | "Reject" | "Needs Human Review";
  advisory_only: true;
  notice: string;
  verified_at: string;
};

export type SyntheticGenerationRequest = {
  count: number;
  seed?: number;
};

export type SyntheticBatchResponse = {
  dataset: SyntheticImageFamilyId;
  batch_id: string;
  seed: number;
  count: number;
  scenes: Array<{
    metadata: SyntheticSceneMetadata;
    metadata_url: string;
    image_url: string;
  }>;
};

export type UserRole = "admin" | "reviewer";

export type AuthUser = {
  user_id: string;
  username: string;
  display_name: string;
  role: UserRole;
  active: boolean;
  created_at: string;
  created_by: string | null;
};

export type AuthStatusResponse = {
  setup_required: boolean;
  authenticated: boolean;
  user: AuthUser | null;
};

export type AuthTokenResponse = {
  access_token: string;
  token_type: "bearer";
  expires_at: string;
  user: AuthUser;
};

export type SetupAdminRequest = {
  username: string;
  display_name: string;
  password: string;
};

export type LoginRequest = {
  username: string;
  password: string;
};

export type CreateUserRequest = {
  username: string;
  display_name: string;
  role: UserRole;
  password: string;
};

export type UpdateUserRequest = {
  role?: UserRole;
  active?: boolean;
  password?: string;
};

export type BenchmarkSemanticEvaluationResponse = {
  evaluation_type: "local_llm_as_judge";
  evaluator_model: string;
  ground_truth_verified: false;
  method_description: string;
  score_classification: string;
  total_questions: number;
  usable_reference_count: number;
  questionable_reference_count: number;
  base_qwen: SemanticModelSummary;
  lora_qwen: SemanticModelSummary;
  questions: Array<{
    question: string;
    reference_answer: string;
    reference_status: "usable" | "questionable";
    reference_explanation: string;
    included_in_aggregate: boolean;
    base_prediction: string;
    base_semantic: {
      semantic_score: number;
      classification: SemanticClassification;
      explanation: string;
    };
    lora_prediction: string;
    lora_semantic: {
      semantic_score: number;
      classification: SemanticClassification;
      explanation: string;
    };
  }>;
};

export type DatasetQuestion = {
  category: string;
  question: string;
  ai_answer: string;
  proposed_reference_answer?: string | null;
  reference_answer?: string | null;
  verification_status: "pending" | "verified";
};

export type DatasetRecord = {
  image_id: string;
  idempotency_key?: string | null;
  image_sha256?: string | null;
  image_filename: string;
  stored_image_path: string;
  image_description: string;
  questions: DatasetQuestion[];
  created_at: string;
};

export type AutoAnalyzeResult = {
  image_description: string;
  questions: Array<{ category: string; question: string }>;
  answers: Array<{ category: string; question: string; answer: string }>;
  proposed_reference_answers?: Array<{ category: string; question: string; answer: string }> | null;
};

export type EvaluationResult = {
  evaluation_id: string;
  image_id: string;
  evaluated_at: string;
  overall_accuracy: number;
  correct_count: number;
  incorrect_count: number;
  category_accuracy: Array<{
    category: string;
    accuracy_percentage: number;
    correct_count: number;
    incorrect_count: number;
    total_count: number;
  }>;
  evaluated_model_name?: string | null;
  is_provisional?: boolean;
  reference_source?: "verified" | "ai_proposed";
  idempotency_key?: string | null;
  question_results: Array<{
    category: string;
    question: string;
    ai_answer: string;
    reference_answer: string;
    evaluation_method: "normalized_exact_match" | "gemini_semantic";
    score: number;
    correctness_label: "correct" | "incorrect";
    explanation?: string | null;
  }>;
};

export type ProvisionalModelId = "base_qwen" | "lora_qwen";

export type ProvisionalModelResult = {
  model_id: ProvisionalModelId;
  model_name: string;
  status: "completed" | "failed";
  error?: string | null;
  evaluation?: EvaluationResult | null;
};

export type ProvisionalEvaluationResponse = {
  image_id: string;
  reference_source: "ai_proposed";
  status: "completed" | "partial" | "failed";
  models: ProvisionalModelResult[];
};

export type OllamaModelAvailability = {
  model_id: ProvisionalModelId;
  model_name: string;
  ollama_model: string;
  available: boolean;
  error?: string | null;
};

export type OllamaModelStatusResponse = {
  models: OllamaModelAvailability[];
};
