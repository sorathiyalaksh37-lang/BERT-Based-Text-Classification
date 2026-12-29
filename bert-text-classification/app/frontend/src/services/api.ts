import axios, { AxiosError } from 'axios';
import { APP_CONFIG } from '../config/constants';
import type {
  BatchPredictRequestPayload,
  BatchPredictResponse,
  ExplainRequestPayload,
  ExplainResponse,
  HealthStatus,
  ModelInfoResponse,
  PredictRequestPayload,
  PredictionResult,
} from '../types/sentiment';

export const apiClient = axios.create({
  baseURL: `${APP_CONFIG.apiBaseUrl}${APP_CONFIG.apiPrefix}`,
  timeout: 30000,
  headers: {
    'Content-Type': 'application/json',
  },
});

export function extractApiError(error: unknown): string {
  if (axios.isAxiosError(error)) {
    const axiosErr = error as AxiosError<{ detail?: string | Array<{ msg?: string }> }>;
    if (!axiosErr.response) {
      return 'Unable to reach the FastAPI backend. Make sure it is running on port 8000.';
    }
    const detail = axiosErr.response.data?.detail;
    if (typeof detail === 'string') {
      return detail;
    }
    if (Array.isArray(detail) && detail.length > 0) {
      return detail.map((d) => d.msg ?? 'Validation error').join('; ');
    }
    return `API error (${axiosErr.response.status})`;
  }
  if (error instanceof Error) {
    return error.message;
  }
  return 'An unexpected error occurred.';
}

export async function fetchHealth(): Promise<HealthStatus> {
  const { data } = await apiClient.get<HealthStatus>('/health');
  return data;
}

export async function fetchModelInfo(): Promise<ModelInfoResponse> {
  const { data } = await apiClient.get<ModelInfoResponse>('/model-info');
  return data;
}

export async function predictSingleReview(
  payload: PredictRequestPayload
): Promise<PredictionResult> {
  const { data } = await apiClient.post<PredictionResult>('/predict', payload);
  return data;
}

export async function predictBatchReviews(
  payload: BatchPredictRequestPayload
): Promise<BatchPredictResponse> {
  const { data } = await apiClient.post<BatchPredictResponse>('/predict/batch', payload);
  return data;
}

export async function explainReview(
  payload: ExplainRequestPayload
): Promise<ExplainResponse> {
  const { data } = await apiClient.post<ExplainResponse>('/explain', payload);
  return data;
}
