import type { LucideIcon } from 'lucide-react';

interface MetricCardProps {
  label: string;
  value: string;
  subtext?: string;
  icon?: LucideIcon;
  accent?: 'indigo' | 'emerald' | 'amber' | 'slate';
}

const ACCENT_BG = {
  indigo: 'text-indigo-400 bg-indigo-500/10 border-indigo-500/20',
  emerald: 'text-emerald-400 bg-emerald-500/10 border-emerald-500/20',
  amber: 'text-amber-400 bg-amber-500/10 border-amber-500/20',
  slate: 'text-slate-300 bg-slate-800 border-slate-700',
};

export function MetricCard({
  label,
  value,
  subtext,
  icon: Icon,
  accent = 'indigo',
}: MetricCardProps) {
  return (
    <div className="rounded-xl border border-slate-800/90 bg-slate-900/70 p-4 shadow-sm transition-colors hover:border-slate-700">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="text-xs font-medium uppercase tracking-wider text-slate-400">
            {label}
          </p>
          <p className="mt-1.5 text-2xl font-semibold tracking-tight text-slate-100">
            {value}
          </p>
          {subtext && <p className="mt-1 text-xs text-slate-400">{subtext}</p>}
        </div>
        {Icon && (
          <div className={`rounded-lg border p-2 ${ACCENT_BG[accent]}`}>
            <Icon className="h-4 w-4" />
          </div>
        )}
      </div>
    </div>
  );
}
