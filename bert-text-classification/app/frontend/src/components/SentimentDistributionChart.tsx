import { Cell, Pie, PieChart, ResponsiveContainer, Tooltip } from 'recharts';

interface SentimentDistributionChartProps {
  positiveCount: number;
  negativeCount: number;
  title?: string;
  subtitle?: string;
}

export function SentimentDistributionChart({
  positiveCount,
  negativeCount,
  title = 'Sentiment Distribution',
  subtitle,
}: SentimentDistributionChartProps) {
  const total = positiveCount + negativeCount;
  if (total === 0) {
    return null;
  }

  const posPct = Number(((positiveCount / total) * 100).toFixed(1));
  const negPct = Number(((negativeCount / total) * 100).toFixed(1));
  const data = [
    { name: 'Positive', value: positiveCount, pct: posPct, color: '#10b981' },
    { name: 'Negative', value: negativeCount, pct: negPct, color: '#f43f5e' },
  ];

  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-4">
      <div className="mb-2">
        <h3 className="text-sm font-semibold text-slate-100">{title}</h3>
        {subtitle && <p className="text-xs text-slate-400">{subtitle}</p>}
      </div>
      <div className="grid items-center gap-4 sm:grid-cols-2">
        <div className="h-44 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <PieChart>
              <Pie
                data={data}
                dataKey="value"
                nameKey="name"
                innerRadius={44}
                outerRadius={68}
                paddingAngle={3}
              >
                {data.map((entry) => (
                  <Cell key={entry.name} fill={entry.color} />
                ))}
              </Pie>
              <Tooltip
                formatter={(val: number, name: string) => [`${val} (${((val / total) * 100).toFixed(1)}%)`, name]}
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 8 }}
              />
            </PieChart>
          </ResponsiveContainer>
        </div>
        <div className="space-y-2.5 text-xs">
          <div className="flex items-center justify-between rounded-lg bg-slate-950/60 px-3 py-2">
            <span className="flex items-center gap-2 text-slate-300">
              <span className="h-2.5 w-2.5 rounded-full bg-emerald-500" />
              Positive
            </span>
            <span className="font-semibold text-emerald-400">
              {positiveCount} ({posPct}%)
            </span>
          </div>
          <div className="flex items-center justify-between rounded-lg bg-slate-950/60 px-3 py-2">
            <span className="flex items-center gap-2 text-slate-300">
              <span className="h-2.5 w-2.5 rounded-full bg-rose-500" />
              Negative
            </span>
            <span className="font-semibold text-rose-400">
              {negativeCount} ({negPct}%)
            </span>
          </div>
          <p className="text-[11px] text-slate-500">Total analyzed: {total}</p>
        </div>
      </div>
    </div>
  );
}
