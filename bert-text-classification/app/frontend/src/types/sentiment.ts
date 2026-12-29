export type SentimentLabel = 0 | 1;
export type SentimentName = 'NEGATIVE' | 'POSITIVE';

export interface PredictRequestPayload {
  text: string;
  use_calibration?: boolean;
  apply_cleaning?: boolean;
  temperature?: number | null;
  threshold?: number | null;
}

export interface BatchPredictRequestPayload {
  texts: string[];
  use_calibration?: boolean;
  apply_cleaning?: boolean;
  temperature?: number | null;
  threshold?: number | null;
}

export interface PredictionResult {
  label: SentimentLabel;
  sentiment: SentimentName;
  negative_probability: number;
  positive_probability: number;
  confidence: number;
  logits: number[];
  is_calibrated: boolean;
  temperature: number;
  applied_threshold: number;
  latency_ms: number;
}

export interface BatchPredictResponse {
  count: number;
  results: PredictionResult[];
  total_latency_ms: number;
}

export interface HealthStatus {
  status: 'ok' | 'degraded';
  model_loaded: boolean;
  calibration_loaded: boolean;
  device: string;
  default_use_calibration: boolean;
}

export interface ValidationConfigRow {
  configuration: string;
  temperature: number;
  threshold: number;
  samples_evaluated: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  roc_auc: number;
  pr_auc: number;
  ece: number;
  mce: number;
  brier_score: number;
  log_loss: number;
  mean_confidence: number;
}

export interface ModelInfoResponse {
  model_name: string;
  model_class: string;
  best_epoch: number | null;
  max_seq_length: number;
  num_labels: number;
  labels: Record<string, string>;
  calibration_enabled_by_default: boolean;
  default_temperature: number;
  default_threshold: number;
  validation_summary: {
    samples_evaluated?: number;
    validation_only?: boolean;
    configurations?: ValidationConfigRow[];
  } | null;
}

export interface HistoryEntry {
  id: string;
  timestamp: string;
  textPreview: string;
  fullText: string;
  mode: 'calibrated' | 'baseline';
  result: PredictionResult;
}

export type ExplainMethod = 'integrated_gradients' | 'gradient_x_input';

export interface ExplainRequestPayload {
  text: string;
  use_calibration?: boolean;
  apply_cleaning?: boolean;
  temperature?: number | null;
  threshold?: number | null;
  method?: ExplainMethod;
  n_steps?: number;
}

export interface TokenAttribution {
  token: string;
  score: number;
  contribution: 'positive' | 'negative' | 'neutral';
}

export interface ExplainResponse {
  text: string;
  label: SentimentLabel;
  sentiment: SentimentName;
  negative_probability: number;
  positive_probability: number;
  confidence: number;
  is_calibrated: boolean;
  temperature: number;
  applied_threshold: number;
  method: ExplainMethod;
  truncated: boolean;
  token_count: number;
  tokens: TokenAttribution[];
  top_positive_tokens: TokenAttribution[];
  top_negative_tokens: TokenAttribution[];
  latency_ms: number;
  limitation_note: string;
}
