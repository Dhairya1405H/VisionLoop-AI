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

export type DatasetQuestion = {
  category: string;
  question: string;
  ai_answer: string;
  reference_answer: string;
  verification_status: "pending" | "verified";
};

export type DatasetRecord = {
  image_id: string;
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
};

export type EvaluationResult = {
  evaluation_id: string;
  image_id: string;
  evaluated_at: string;
  overall_accuracy: number;
  correct_count: number;
  incorrect_count: number;
  evaluated_model_name?: string | null;
  question_results: Array<{
    category: string;
    question: string;
    score: number;
    correctness_label: "correct" | "incorrect";
  }>;
};
