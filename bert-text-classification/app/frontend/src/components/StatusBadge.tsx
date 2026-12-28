import type { ReactNode } from 'react';

interface StatusBadgeProps {
  tone: 'emerald' | 'rose' | 'indigo' | 'amber' | 'slate';
  children: ReactNode;
}

const TONE_CLASSES: Record<StatusBadgeProps['tone'], string> = {
  emerald: 'bg-emerald-500/10 text-emerald-300 border-emerald-500/30',
  rose: 'bg-rose-500/10 text-rose-300 border-rose-500/30',
  indigo: 'bg-indigo-500/10 text-indigo-300 border-indigo-500/30',
  amber: 'bg-amber-500/10 text-amber-300 border-amber-500/30',
  slate: 'bg-slate-800/80 text-slate-300 border-slate-700',
};

export function StatusBadge({ tone, children }: StatusBadgeProps) {
  return (
    <span
      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-medium ${TONE_CLASSES[tone]}`}
    >
      {children}
    </span>
  );
}
