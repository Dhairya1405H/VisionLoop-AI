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
