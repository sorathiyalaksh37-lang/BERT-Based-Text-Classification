import { useCallback, useEffect, useState } from 'react';
import { extractApiError, fetchHealth, fetchModelInfo } from '../services/api';
import type { HealthStatus, HistoryEntry, ModelInfoResponse, PredictionResult } from '../types/sentiment';

export function useBackendStatus() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [modelInfo, setModelInfo] = useState<ModelInfoResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const h = await fetchHealth();
      setHealth(h);
      if (h.model_loaded) {
        const info = await fetchModelInfo();
        setModelInfo(info);
      }
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  return { health, modelInfo, loading, error, refresh };
}

const SESSION_KEY = 'bert_sentiment_session_history';

export function usePredictionHistory() {
  const [history, setHistory] = useState<HistoryEntry[]>(() => {
    try {
      const raw = sessionStorage.getItem(SESSION_KEY);
      return raw ? (JSON.parse(raw) as HistoryEntry[]) : [];
    } catch {
      return [];
    }
  });

  const addEntry = useCallback((text: string, result: PredictionResult) => {
    const entry: HistoryEntry = {
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      timestamp: new Date().toLocaleTimeString(),
      textPreview: text.length > 100 ? `${text.slice(0, 100)}...` : text,
      fullText: text,
      mode: result.is_calibrated ? 'calibrated' : 'baseline',
      result,
    };
    setHistory((prev) => {
      const next = [entry, ...prev].slice(0, 50);
      try {
        sessionStorage.setItem(SESSION_KEY, JSON.stringify(next));
      } catch {
        // Ignore storage quota issues
      }
      return next;
    });
  }, []);

  const clearHistory = useCallback(() => {
    setHistory([]);
    try {
      sessionStorage.removeItem(SESSION_KEY);
    } catch {
      // Ignore
    }
  }, []);

  return { history, addEntry, clearHistory };
}
