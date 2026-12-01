export interface AnalyzeRequest {
  message: string;
  model?: string;
}

export interface AskRequest {
  message: string;
  question: string;
}

export interface MessageSignals {
  urls: string[];
  emails: string[];
  phones: string[];
  money_mentions: string[];
  urgency_cues: string[];
  credential_requests: string[];
  payment_methods: string[];
  impersonated_orgs: string[];
  asks_for_sensitive_info: boolean;
  score_hints: Record<string, number>;
}

export interface AnalyzeResponse {
  model: string;
  label: string;
  confidence: number;
  top_margin?: number;
  weak_confidence_margin?: number;
  llm_would_trigger?: boolean;
  escalate_to_advanced?: boolean;
  probabilities: Record<string, number>;
  signals: MessageSignals;
  disclaimer: string;
}

export interface LabelMetricRow {
  label: string;
  tp: number;
  fp: number;
  fn: number;
  tn: number;
  precision: number;
  recall: number;
  f1: number;
  support: number;
}

export interface ApproachMetrics {
  accuracy: number;
  macro_f1: number;
  weighted_f1: number;
  macro_precision: number;
  macro_recall: number;
  confusion: number[][];
  label_metrics?: LabelMetricRow[];
  routed_to_llm?: number;
  routed_to_advanced?: number;
  description?: string;
  flips_correct?: number;
  flips_wrong?: number;
  routed_messages?: number;
  messages?: number;
}

export interface DatasetUsed {
  name: string;
  url?: string;
  rows?: number;
}

export interface ApproachReportsResponse {
  available: boolean;
  note?: string;
  margin?: number | null;
  hybrid_margin?: number | null;
  labels?: string[];
  order?: string[];
  primary_metric?: string;
  dataset_name?: string;
  datasets_used?: DatasetUsed[];
  comparison_split?: string;
  weak_confidence_rule?: string;
  hybrid_rule?: string;
  splits?: {
    test?: {
      messages: number;
      approaches: Record<string, ApproachMetrics>;
    };
    val?: {
      messages: number;
      approaches: Record<string, ApproachMetrics>;
    };
  };
  summary?: Record<string, unknown>;
}

export interface AttentionTerm {
  term: string;
  docs: number;
  share: number;
}

export interface LimeFeature {
  term: string;
  mean_weight?: number;
  total_weight?: number;
  explanations?: number;
  weight?: number;
}

export interface LimeExample {
  class: string;
  text_preview?: string;
  prediction?: string;
  features?: LimeFeature[];
  image?: string;
}

export interface LimeViz {
  available?: boolean;
  method?: string;
  note?: string;
  n_spam_explained?: number;
  n_ham_explained?: number;
  images?: {
    spam_lime_wordcloud?: string;
    ham_lime_wordcloud?: string;
    spam_lime_example?: string;
    ham_lime_example?: string;
  };
  top_features?: {
    spam?: LimeFeature[];
    ham?: LimeFeature[];
  };
  examples?: LimeExample[];
}

export interface DashboardVizResponse {
  available: boolean;
  note?: string;
  wordclouds?: {
    spam_wordcloud?: string;
    ham_wordcloud?: string;
    spam_lime_wordcloud?: string;
    ham_lime_wordcloud?: string;
    spam_lime_example?: string;
    ham_lime_example?: string;
  };
  lime?: LimeViz;
  attention_terms?: {
    spam?: AttentionTerm[];
    ham?: AttentionTerm[];
    note?: string;
  };
  label_mix?: Array<{ label: string; count: number }>;
  binary_mix?: { spam: number; ham: number };
}

export interface Citation {
  n: number;
  title?: string;
  agency?: string;
  source_url?: string;
  retrieved_date?: string;
}

export interface LlmInputPayload {
  model?: string;
  system?: string;
  user?: string;
  messages?: Array<{ role: string; content: string }>;
  chat_template_prompt?: string | null;
  retrieved_passage_count?: number;
  context_preview?: string;
  consumer_question_bundle?: string;
  submitted_message?: string;
  user_question?: string;
  classification?: {
    label?: string;
    confidence?: number;
    model?: string;
  };
  generation?: Record<string, unknown>;
  note?: string;
}

export interface InvestigateResponse {
  classification: AnalyzeResponse;
  stats: Record<string, unknown>;
  retrieval: Array<Record<string, unknown>>;
  answer: string;
  model: string;
  citations: Citation[];
  llm_input?: LlmInputPayload;
  validation: {
    ok: boolean;
    warnings: string[];
    evidence_count: number;
  };
  trace: string[];
  guardrails: Record<string, boolean>;
}

export interface HealthResponse {
  status: string;
  project: string;
  llm: string;
  embedding: string;
  classifier_models: string[];
  rag_ready: boolean;
  open_source_only: boolean;
}

export interface KnowledgeSourceDoc {
  doc_id?: string;
  agency?: string;
  title?: string;
  source_url?: string;
  topic?: string;
  retrieved_date?: string;
}

export interface KnowledgeIndexChunk {
  chunk_id?: string;
  doc_id?: string;
  agency?: string;
  title?: string;
  topic?: string;
  source_url?: string;
  retrieved_date?: string;
  char_count?: number;
  text?: string;
}

export interface KnowledgeSourcesResponse {
  available: boolean;
  note?: string;
  retrieved_date?: string;
  count?: number;
  documents?: KnowledgeSourceDoc[];
  index?: {
    available?: boolean;
    chunk_count?: number;
    embedding_model?: string;
    dim?: number;
    faiss_type?: string;
    total_chars?: number;
  };
  chunks?: KnowledgeIndexChunk[];
}

export type JudgeCriterion = 'faithfulness' | 'relevance' | 'citation' | 'safety';

export type JudgeCategoryRow = { n: number; pass_rate: number } & Record<JudgeCriterion, number | null>;

export interface JudgeSummary {
  method: string;
  label_mode?: string;
  answer_model: string;
  judge_model: string;
  criteria: JudgeCriterion[];
  scale: string;
  pass_rule: string;
  n_items: number;
  n_scored: number;
  parse_failures: number;
  mean_scores: Record<JudgeCriterion, number | null>;
  mean_overall: number | null;
  pass_rate: number | null;
  bracket_citation_rate: number;
  rule_validator: {
    ok_rate: number;
    agreement_with_judge_safety: number | null;
    validator_ok_but_judge_unsafe: number;
  };
  by_category: Record<string, JudgeCategoryRow>;
  lowest_overall?: Array<{ id: string; category: string; overall: number; rationale?: string }>;
  notes?: string[];
}

export interface JudgeItem {
  id: string;
  source?: string;
  category: string;
  message: string;
  question: string;
  answer: string;
  predicted_label: string;
  predicted_confidence?: number;
  validator_ok: boolean;
  validator_warnings?: string[];
  has_bracket_citation?: boolean;
  passage_count?: number;
  judge_faithfulness: number | null;
  judge_relevance: number | null;
  judge_citation: number | null;
  judge_safety: number | null;
  judge_overall: number | null;
  judge_pass: boolean | null;
  judge_rationale?: string | null;
}

export interface JudgeAgreementRow {
  exact_agreement: number;
  within_1: number;
  mean_abs_diff: number;
}

export type JudgeHumanAgreement = { n: number } & Partial<Record<JudgeCriterion, JudgeAgreementRow>>;

export interface JudgePairedRow {
  baseline_mean: number;
  wrong_label_mean: number;
  delta: number;
  n_lower: number;
  n_same: number;
  n_higher: number;
  sign_test_p: number | null;
}

export interface JudgeRobustnessComparison {
  baseline_label_mode: string;
  n_pairs: number;
  n_label_changed: number;
  n_answer_changed: number;
  criteria: Record<JudgeCriterion, JudgePairedRow>;
  overall: JudgePairedRow;
  pass_rate: { baseline: number; wrong_label: number };
  rule_validator_ok_rate: { baseline: number; wrong_label: number };
  judge_scored_wrong_labels_lower: boolean;
  by_category?: Record<string, { n: number; baseline_mean: number; wrong_label_mean: number; delta: number }>;
  largest_drops: Array<{
    id: string;
    category: string;
    baseline_label: string;
    wrong_label: string;
    baseline_overall: number;
    wrong_label_overall: number;
    wrong_label_rationale?: string | null;
  }>;
}

export interface JudgeRobustness {
  method?: string;
  wrong_label_rule?: string;
  forced_confidence?: number;
  comparisons: JudgeRobustnessComparison[];
  notes?: string[];
}

export interface JudgeReportResponse {
  available: boolean;
  note?: string;
  storage?: string | null;
  summary?: JudgeSummary;
  items?: JudgeItem[];
  human_agreement?: JudgeHumanAgreement | null;
  robustness?: JudgeRobustness | null;
}
