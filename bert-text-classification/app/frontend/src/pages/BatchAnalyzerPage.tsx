import { useState } from 'react';
import { AlertCircle, Layers, Loader2 } from 'lucide-react';
import { SentimentDistributionChart } from '../components/SentimentDistributionChart';
import { StatusBadge } from '../components/StatusBadge';
import { APP_CONFIG } from '../config/constants';
import { extractApiError, predictBatchReviews } from '../services/api';
import type { BatchPredictResponse, PredictionResult } from '../types/sentiment';
import { formatPercent, truncateText } from '../utils/formatters';

interface BatchAnalyzerPageProps {
  onRecordHistory: (text: string, result: PredictionResult) => void;
}

const DEFAULT_BATCH = [
  'I absolutely loved this movie. The acting was excellent and the story was wonderful.',
  'This movie was terrible. The acting was boring and the story was disappointing.',
  'A visually impressive sci-fi film with a memorable soundtrack.',
].join('\n');

export function BatchAnalyzerPage({ onRecordHistory }: BatchAnalyzerPageProps) {
  const [rawText, setRawText] = useState(DEFAULT_BATCH);
  const [useCalibration, setUseCalibration] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [response, setResponse] = useState<BatchPredictResponse | null>(null);
  const [submittedTexts, setSubmittedTexts] = useState<string[]>([]);

  const lines = rawText
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0);

  const tooMany = lines.length > APP_CONFIG.maxBatchSize;
  const canSubmit = lines.length > 0 && !tooMany && !loading;

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();
    if (!canSubmit) return;

    setLoading(true);
    setError(null);
    setResponse(null);
    try {
      const res = await predictBatchReviews({
        texts: lines,
        use_calibration: useCalibration,
      });
      setResponse(res);
      setSubmittedTexts(lines);
      lines.forEach((t, i) => {
        if (res.results[i]) {
          onRecordHistory(t, res.results[i]);
        }
      });
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }

  const posCount = response?.results.filter((r) => r.label === 1).length ?? 0;
  const negCount = response?.results.filter((r) => r.label === 0).length ?? 0;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-100">
          Batch Analyzer
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Submit up to {APP_CONFIG.maxBatchSize} movie reviews (one per line) to `/api/v1/predict/batch`.
        </p>
      </div>

      <form
        onSubmit={handleSubmit}
        className="rounded-xl border border-slate-800 bg-slate-900/70 p-5"
      >
        <label htmlFor="batch-input" className="text-sm font-medium text-slate-200">
          Reviews (one per line)
        </label>
        <textarea
          id="batch-input"
          rows={7}
          value={rawText}
          onChange={(e) => setRawText(e.target.value)}
          className="mt-2 w-full rounded-lg border border-slate-800 bg-slate-950/80 p-3.5 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <span className={tooMany ? 'text-rose-400' : 'text-slate-400'}>
              {lines.length} / {APP_CONFIG.maxBatchSize} reviews detected
            </span>
            <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={useCalibration}
                onChange={(e) => setUseCalibration(e.target.checked)}
                className="rounded border-slate-700 bg-slate-900 text-indigo-500"
              />
              Use Calibration (T=2.1931, thr=0.43)
            </label>
          </div>

          <button
            type="submit"
            disabled={!canSubmit}
            className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
          >
            {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Layers className="h-4 w-4" />}
            {loading ? 'Processing Batch...' : 'Run Batch Inference'}
          </button>
        </div>
      </form>

      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <p>{error}</p>
        </div>
      )}

      {response && (
        <div className="space-y-4">
          <SentimentDistributionChart
            positiveCount={posCount}
            negativeCount={negCount}
            title="Batch Sentiment Distribution"
            subtitle={`Computed from ${response.count} live API predictions (total latency ${response.total_latency_ms.toFixed(2)} ms)`}
          />
          <div className="space-y-4 rounded-xl border border-slate-800 bg-slate-900/70 p-5">
            <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800 pb-3">
              <div className="flex flex-wrap items-center gap-2">
                <StatusBadge tone="slate">Total: {response.count}</StatusBadge>
                <StatusBadge tone="emerald">
                  Positive: {posCount} ({((posCount / Math.max(response.count, 1)) * 100).toFixed(1)}%)
                </StatusBadge>
                <StatusBadge tone="rose">
                  Negative: {negCount} ({((negCount / Math.max(response.count, 1)) * 100).toFixed(1)}%)
                </StatusBadge>
              </div>
              <span className="text-xs text-slate-400">
                Total latency: <strong className="text-slate-200">{response.total_latency_ms.toFixed(2)} ms</strong>
              </span>
            </div>

          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-3">#</th>
                  <th className="py-2 pr-4">Review</th>
                  <th className="py-2 px-3">Sentiment</th>
                  <th className="py-2 px-3 text-right">Positive Prob</th>
                  <th className="py-2 px-3 text-right">Negative Prob</th>
                  <th className="py-2 pl-3 text-right">Confidence</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {response.results.map((r, i) => (
                  <tr key={i}>
                    <td className="py-2.5 pr-3 text-slate-500">{i + 1}</td>
                    <td className="py-2.5 pr-4 text-slate-200">
                      {truncateText(submittedTexts[i] ?? '', 85)}
                    </td>
                    <td className="py-2.5 px-3">
                      <StatusBadge tone={r.label === 1 ? 'emerald' : 'rose'}>
                        {r.sentiment}
                      </StatusBadge>
                    </td>
                    <td className="py-2.5 px-3 text-right text-emerald-400">
                      {formatPercent(r.positive_probability)}
                    </td>
                    <td className="py-2.5 px-3 text-right text-rose-400">
                      {formatPercent(r.negative_probability)}
                    </td>
                    <td className="py-2.5 pl-3 text-right font-medium text-slate-100">
                      {formatPercent(r.confidence)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          </div>
        </div>
      )}
    </div>
  );
}
