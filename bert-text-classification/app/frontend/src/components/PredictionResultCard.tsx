import { Bar, BarChart, Cell, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { CheckCircle2, XCircle } from 'lucide-react';
import type { PredictionResult } from '../types/sentiment';
import { formatPercent } from '../utils/formatters';
import { StatusBadge } from './StatusBadge';

interface PredictionResultCardProps {
  title?: string;
  result: PredictionResult;
}

export function PredictionResultCard({ title, result }: PredictionResultCardProps) {
  const isPositive = result.sentiment === 'POSITIVE';
  const chartData = [
    { name: 'Negative (0)', prob: Number((result.negative_probability * 100).toFixed(2)), fill: '#f43f5e' },
    { name: 'Positive (1)', prob: Number((result.positive_probability * 100).toFixed(2)), fill: '#10b981' },
  ];

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/75 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div className="flex items-center gap-2">
          {isPositive ? (
            <CheckCircle2 className="h-5 w-5 text-emerald-400" />
          ) : (
            <XCircle className="h-5 w-5 text-rose-400" />
          )}
          <span className="text-sm font-medium text-slate-300">
            {title ?? 'Sentiment Prediction'}
          </span>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge tone={result.is_calibrated ? 'indigo' : 'slate'}>
            {result.is_calibrated ? 'Calibrated' : 'Baseline'}
          </StatusBadge>
          <StatusBadge tone={isPositive ? 'emerald' : 'rose'}>
            {result.sentiment}
          </StatusBadge>
        </div>
      </div>

      <div className="mt-4 grid gap-4 sm:grid-cols-3">
        <div className="rounded-lg bg-slate-950/60 p-3">
          <p className="text-xs text-slate-400">Predicted Confidence</p>
          <p className="mt-1 text-xl font-semibold text-slate-100">
            {formatPercent(result.confidence)}
          </p>
        </div>
        <div className="rounded-lg bg-slate-950/60 p-3">
          <p className="text-xs text-slate-400">Positive Prob</p>
          <p className="mt-1 text-xl font-semibold text-emerald-400">
            {formatPercent(result.positive_probability)}
          </p>
        </div>
        <div className="rounded-lg bg-slate-950/60 p-3">
          <p className="text-xs text-slate-400">Negative Prob</p>
          <p className="mt-1 text-xl font-semibold text-rose-400">
            {formatPercent(result.negative_probability)}
          </p>
        </div>
      </div>

      <div className="mt-4 h-36 w-full">
        <ResponsiveContainer width="100%" height="100%">
          <BarChart data={chartData} layout="vertical" margin={{ top: 4, right: 16, left: 16, bottom: 4 }}>
            <XAxis type="number" domain={[0, 100]} tick={{ fill: '#94a3b8', fontSize: 11 }} unit="%" />
            <YAxis type="category" dataKey="name" width={90} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
            <Tooltip
              formatter={(v: number) => `${v.toFixed(2)}%`}
              contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 8 }}
            />
            <Bar dataKey="prob" radius={[0, 6, 6, 0]}>
              {chartData.map((entry) => (
                <Cell key={entry.name} fill={entry.fill} />
              ))}
            </Bar>
          </BarChart>
        </ResponsiveContainer>
      </div>

      <div className="mt-3 flex flex-wrap gap-x-5 gap-y-1 border-t border-slate-800/80 pt-3 text-xs text-slate-400">
        <span>Temperature: <strong className="text-slate-200">{result.temperature.toFixed(4)}</strong></span>
        <span>Applied Threshold: <strong className="text-slate-200">{result.applied_threshold.toFixed(2)}</strong></span>
        <span>Latency: <strong className="text-slate-200">{result.latency_ms.toFixed(2)} ms</strong></span>
      </div>
    </div>
  );
}
