import { Bar, BarChart, Cell, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { Info } from 'lucide-react';
import type { ExplainResponse } from '../types/sentiment';
import { StatusBadge } from './StatusBadge';

interface ExplanationPanelProps {
  explanation: ExplainResponse;
}

const CONTRIB_STYLES = {
  positive: 'bg-emerald-500/20 text-emerald-200 border-emerald-500/40',
  negative: 'bg-rose-500/20 text-rose-200 border-rose-500/40',
  neutral: 'bg-slate-800/70 text-slate-300 border-slate-700/60',
} as const;

export function ExplanationPanel({ explanation }: ExplanationPanelProps) {
  const rankedChartData = [
    ...explanation.top_positive_tokens.slice(0, 6),
    ...explanation.top_negative_tokens.slice(0, 6),
  ]
    .sort((a, b) => Math.abs(b.score) - Math.abs(a.score))
    .slice(0, 10)
    .map((item) => ({
      token: item.token,
      score: Number(item.score.toFixed(4)),
      fill: item.score >= 0 ? '#10b981' : '#f43f5e',
    }));

  return (
    <div className="space-y-5 rounded-xl border border-slate-800 bg-slate-900/75 p-5">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-slate-800 pb-3">
        <div>
          <h3 className="text-base font-semibold text-slate-100">
            Token Attribution Explanation
          </h3>
          <p className="text-xs text-slate-400">
            Method: <strong className="text-slate-200">{explanation.method}</strong> ·{' '}
            {explanation.token_count} words · {explanation.latency_ms.toFixed(1)} ms
            {explanation.truncated ? ' (truncated to 256 BERT tokens)' : ''}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <StatusBadge tone={explanation.is_calibrated ? 'indigo' : 'slate'}>
            {explanation.is_calibrated ? `Calibrated (T=${explanation.temperature.toFixed(2)})` : 'Baseline (T=1.0)'}
          </StatusBadge>
          <StatusBadge tone={explanation.label === 1 ? 'emerald' : 'rose'}>
            {explanation.sentiment}
          </StatusBadge>
        </div>
      </div>

      {/* Highlighted Token Flow */}
      <div>
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-400">
          <span>Highlighted Token Contributions</span>
          <div className="flex items-center gap-3">
            <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-sm bg-emerald-500/60" /> Positive</span>
            <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-sm bg-rose-500/60" /> Negative</span>
            <span className="inline-flex items-center gap-1"><span className="h-2.5 w-2.5 rounded-sm bg-slate-700" /> Neutral / Low</span>
          </div>
        </div>
        <div className="flex flex-wrap gap-1.5 rounded-lg border border-slate-800 bg-slate-950/70 p-3.5">
          {explanation.tokens.map((tok, idx) => (
            <span
              key={`${tok.token}-${idx}`}
              title={`Score: ${tok.score.toFixed(4)} (${tok.contribution})`}
              className={`rounded border px-1.5 py-0.5 text-xs font-medium ${CONTRIB_STYLES[tok.contribution]}`}
            >
              {tok.token}
            </span>
          ))}
        </div>
      </div>

      {/* Ranked Attribution Bar Chart & Top Word Lists */}
      <div className="grid gap-6 lg:grid-cols-2">
        <div>
          <h4 className="mb-2 text-xs font-semibold uppercase tracking-wider text-slate-400">
            Top Influential Tokens (Ranked)
          </h4>
          {rankedChartData.length > 0 ? (
            <div className="h-60 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={rankedChartData} layout="vertical" margin={{ top: 4, right: 16, left: 16, bottom: 4 }}>
                  <XAxis type="number" tick={{ fill: '#94a3b8', fontSize: 11 }} />
                  <YAxis type="category" dataKey="token" width={85} tick={{ fill: '#cbd5e1', fontSize: 11 }} />
                  <ReferenceLine x={0} stroke="#475569" />
                  <Tooltip
                    formatter={(val: number) => [val.toFixed(4), 'Attribution']}
                    contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 8 }}
                  />
                  <Bar dataKey="score" radius={[4, 4, 4, 4]}>
                    {rankedChartData.map((entry, idx) => (
                      <Cell key={`${entry.token}-${idx}`} fill={entry.fill} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <p className="text-xs text-slate-500">No non-zero token attributions found.</p>
          )}
        </div>

        <div className="grid gap-4 sm:grid-cols-2">
          <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-3">
            <h4 className="text-xs font-semibold text-emerald-300">Top Positive Words</h4>
            <ul className="mt-2 space-y-1.5 text-xs">
              {explanation.top_positive_tokens.length === 0 ? (
                <li className="text-slate-500">None detected</li>
              ) : (
                explanation.top_positive_tokens.slice(0, 6).map((t, i) => (
                  <li key={`${t.token}-${i}`} className="flex justify-between text-slate-200">
                    <span>{t.token}</span>
                    <span className="font-mono text-emerald-400">+{t.score.toFixed(4)}</span>
                  </li>
                ))
              )}
            </ul>
          </div>
          <div className="rounded-lg border border-rose-500/20 bg-rose-500/5 p-3">
            <h4 className="text-xs font-semibold text-rose-300">Top Negative Words</h4>
            <ul className="mt-2 space-y-1.5 text-xs">
              {explanation.top_negative_tokens.length === 0 ? (
                <li className="text-slate-500">None detected</li>
              ) : (
                explanation.top_negative_tokens.slice(0, 6).map((t, i) => (
                  <li key={`${t.token}-${i}`} className="flex justify-between text-slate-200">
                    <span>{t.token}</span>
                    <span className="font-mono text-rose-400">{t.score.toFixed(4)}</span>
                  </li>
                ))
              )}
            </ul>
          </div>
        </div>
      </div>

      {/* Required Causal-Reasoning Disclaimer */}
      <div className="flex items-start gap-2.5 rounded-lg border border-slate-800 bg-slate-950/60 p-3 text-xs text-slate-400">
        <Info className="mt-0.5 h-4 w-4 shrink-0 text-indigo-400" />
        <p>{explanation.limitation_note}</p>
      </div>
    </div>
  );
}
