import { History, Trash2 } from 'lucide-react';
import { StatusBadge } from '../components/StatusBadge';
import type { HistoryEntry } from '../types/sentiment';
import { formatPercent } from '../utils/formatters';

interface HistoryPageProps {
  history: HistoryEntry[];
  onClear: () => void;
}

export function HistoryPage({ history, onClear }: HistoryPageProps) {
  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-100">
            Prediction History
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Session-only local history stored in browser memory/sessionStorage (never sent to external services).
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
      )}
    </div>
  );
}
