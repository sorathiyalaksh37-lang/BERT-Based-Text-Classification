import { CheckCircle2, Clock, History, Trash2, XCircle } from 'lucide-react';
import { MetricCard } from '../components/MetricCard';
import { SentimentDistributionChart } from '../components/SentimentDistributionChart';
import { StatusBadge } from '../components/StatusBadge';
import type { HistoryEntry } from '../types/sentiment';
import { formatPercent } from '../utils/formatters';

interface HistoryPageProps {
  history: HistoryEntry[];
  onClear: () => void;
}

export function HistoryPage({ history, onClear }: HistoryPageProps) {
  const posCount = history.filter((h) => h.result.label === 1).length;
  const negCount = history.filter((h) => h.result.label === 0).length;
  const latest = history[0] ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-100">
            Prediction History
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Browser-session history stored in <code className="text-slate-300">sessionStorage</code> only (temporary per-tab storage, not a permanent database).
          </p>
        </div>
        {history.length > 0 && (
          <button
            type="button"
            onClick={onClear}
            className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-300 hover:border-rose-500/40 hover:text-rose-300"
          >
            <Trash2 className="h-3.5 w-3.5" />
            Clear Session History
          </button>
        )}
      </div>

      {history.length === 0 ? (
        <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-slate-800 bg-slate-900/40 p-12 text-center">
          <History className="h-8 w-8 text-slate-500" />
          <p className="mt-3 text-sm font-medium text-slate-300">No predictions in this session yet</p>
          <p className="mt-1 text-xs text-slate-500">
            Run an analysis in Single Review Analyzer or Batch Analyzer to see results here.
          </p>
        </div>
      ) : (
        <>
          <div className="grid gap-4 sm:grid-cols-3">
            <MetricCard label="Total Session Predictions" value={String(history.length)} icon={History} />
            <MetricCard
              label="Positive Predictions"
              value={`${posCount} (${((posCount / history.length) * 100).toFixed(1)}%)`}
              icon={CheckCircle2}
              accent="emerald"
            />
            <MetricCard
              label="Negative Predictions"
              value={`${negCount} (${((negCount / history.length) * 100).toFixed(1)}%)`}
              icon={XCircle}
              accent="amber"
            />
          </div>

          <div className="grid gap-6 lg:grid-cols-2">
            <SentimentDistributionChart
              positiveCount={posCount}
              negativeCount={negCount}
              title="Session Sentiment Distribution"
              subtitle="Derived strictly from predictions run in this browser session"
            />
            {latest && (
              <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4 flex flex-col justify-between">
                <div>
                  <div className="flex items-center justify-between gap-2">
                    <h3 className="text-sm font-semibold text-slate-100">Most Recent Activity</h3>
                    <span className="inline-flex items-center gap-1 text-xs text-slate-400">
                      <Clock className="h-3.5 w-3.5" />
                      {latest.timestamp}
                    </span>
                  </div>
                  <p className="mt-3 text-xs leading-relaxed text-slate-300">{latest.textPreview}</p>
                </div>
                <div className="mt-4 flex flex-wrap items-center gap-2 border-t border-slate-800 pt-3">
                  <StatusBadge tone={latest.result.label === 1 ? 'emerald' : 'rose'}>
                    {latest.result.sentiment}
                  </StatusBadge>
                  <StatusBadge tone={latest.mode === 'calibrated' ? 'indigo' : 'slate'}>
                    {latest.mode}
                  </StatusBadge>
                  <span className="ml-auto text-xs text-slate-400">
                    Confidence: <strong className="text-slate-100">{formatPercent(latest.result.confidence)}</strong>
                  </span>
                </div>
              </div>
            )}
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/70">
            <table className="w-full text-left text-xs text-slate-300">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="p-3">Time</th>
                  <th className="p-3">Review</th>
                  <th className="p-3">Mode</th>
                  <th className="p-3">Sentiment</th>
                  <th className="p-3 text-right">Confidence</th>
                  <th className="p-3 text-right">Threshold</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {history.map((item) => (
                  <tr key={item.id}>
                    <td className="whitespace-nowrap p-3 text-slate-500">{item.timestamp}</td>
                    <td className="p-3 text-slate-200">{item.textPreview}</td>
                    <td className="p-3">
                      <StatusBadge tone={item.mode === 'calibrated' ? 'indigo' : 'slate'}>
                        {item.mode}
                      </StatusBadge>
                    </td>
                    <td className="p-3">
                      <StatusBadge tone={item.result.label === 1 ? 'emerald' : 'rose'}>
                        {item.result.sentiment}
                      </StatusBadge>
                    </td>
                    <td className="p-3 text-right font-medium text-slate-100">
                      {formatPercent(item.result.confidence)}
                    </td>
                    <td className="p-3 text-right text-slate-400">
                      {item.result.applied_threshold.toFixed(2)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}
