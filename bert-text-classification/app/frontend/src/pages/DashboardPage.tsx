import {
  AlertTriangle,
  Cpu,
  Gauge,
  Server,
  ShieldCheck,
  SlidersHorizontal,
} from 'lucide-react';
import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { MetricCard } from '../components/MetricCard';
import { StatusBadge } from '../components/StatusBadge';
import { APP_CONFIG, PHASE8_VALIDATION_COMPARISON } from '../config/constants';
import type { HealthStatus, ModelInfoResponse } from '../types/sentiment';
import { formatMetric, formatPercent } from '../utils/formatters';

interface DashboardPageProps {
  health: HealthStatus | null;
  modelInfo: ModelInfoResponse | null;
  loading: boolean;
  error: string | null;
}

export function DashboardPage({ health, modelInfo, loading, error }: DashboardPageProps) {
  const isReady = health?.status === 'ok';
  const defaultTemp = modelInfo?.default_temperature ?? APP_CONFIG.defaultTemperature;
  const defaultThr = modelInfo?.default_threshold ?? APP_CONFIG.defaultThreshold;

  const valRows =
    modelInfo?.validation_summary?.configurations ?? PHASE8_VALIDATION_COMPARISON;
  const chartData = valRows.map((row, idx) => ({
    name: ['Config A (0.50)', 'Config B (Cal 0.50)', 'Config C (Cal 0.43)'][idx] ?? row.configuration,
    Accuracy: Number((row.accuracy * 100).toFixed(2)),
    F1: Number((row.f1 * 100).toFixed(2)),
    'ECE x100': Number((row.ece * 100).toFixed(2)),
  }));

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-100">
            System Overview
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Live backend status and Phase 8 validation summary (`4,956` IMDb validation samples).
          </p>
        </div>
        <StatusBadge tone={isReady ? 'emerald' : 'amber'}>
          {loading ? 'Checking API...' : isReady ? 'Connected & Ready' : 'Backend Unavailable'}
        </StatusBadge>
      </div>

      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-amber-500/30 bg-amber-500/10 p-4 text-sm text-amber-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" />
          <div>
            <p className="font-medium">Backend connection notice</p>
            <p className="mt-0.5 text-amber-200/80">{error}</p>
          </div>
        </div>
      )}

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard
          label="Model Architecture"
          value={modelInfo?.model_name ?? 'bert-base-uncased'}
          subtext={`Epoch ${modelInfo?.best_epoch ?? 3} · ${modelInfo?.max_seq_length ?? 256} max tokens`}
          icon={Server}
        />
        <MetricCard
          label="Compute Device"
          value={(health?.device ?? 'offline').toUpperCase()}
          subtext={health?.model_loaded ? 'Cached in memory' : 'Waiting for backend'}
          icon={Cpu}
          accent={health?.model_loaded ? 'emerald' : 'amber'}
        />
        <MetricCard
          label="Temperature Scaling"
          value={`T = ${defaultTemp.toFixed(6)}`}
          subtext={health?.calibration_loaded ? 'Active by default' : 'Phase 8 calibrated value'}
          icon={Gauge}
        />
        <MetricCard
          label="Decision Threshold"
          value={defaultThr.toFixed(2)}
          subtext="Optimized on validation F1"
          icon={SlidersHorizontal}
          accent="emerald"
        />
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h3 className="text-base font-semibold text-slate-100">
              Validation Performance Comparison (Config A vs. B vs. C)
            </h3>
            <p className="mt-0.5 text-xs text-slate-400">
              Validation-only results on 4,956 IMDb validation samples — not official test-set performance.
            </p>
          </div>
          <StatusBadge tone="indigo">
            <ShieldCheck className="h-3.5 w-3.5" />
            Official Test Set Untouched
          </StatusBadge>
        </div>

        <div className="mt-4 h-72 w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 16, left: 0, bottom: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
              <XAxis dataKey="name" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
              <YAxis tick={{ fill: '#94a3b8', fontSize: 12 }} />
              <Tooltip
                contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 8 }}
              />
              <Legend />
              <Bar dataKey="Accuracy" fill="#6366f1" radius={[4, 4, 0, 0]} />
              <Bar dataKey="F1" fill="#10b981" radius={[4, 4, 0, 0]} />
              <Bar dataKey="ECE x100" fill="#f59e0b" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>

        <div className="mt-4 overflow-x-auto">
          <table className="w-full text-left text-xs text-slate-300">
            <thead className="border-b border-slate-800 text-slate-400">
              <tr>
                <th className="py-2 pr-4">Configuration</th>
                <th className="py-2 px-3 text-right">Accuracy</th>
                <th className="py-2 px-3 text-right">Precision</th>
                <th className="py-2 px-3 text-right">Recall</th>
                <th className="py-2 px-3 text-right">F1</th>
                <th className="py-2 px-3 text-right">ECE</th>
                <th className="py-2 pl-3 text-right">Log Loss</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/70">
              {valRows.map((row) => (
                <tr key={row.configuration}>
                  <td className="py-2.5 pr-4 font-medium text-slate-200">{row.configuration}</td>
                  <td className="py-2.5 px-3 text-right">{formatPercent(row.accuracy)}</td>
                  <td className="py-2.5 px-3 text-right">{formatPercent(row.precision)}</td>
                  <td className="py-2.5 px-3 text-right">{formatPercent(row.recall)}</td>
                  <td className="py-2.5 px-3 text-right font-medium text-emerald-400">
                    {formatMetric(row.f1)}
                  </td>
                  <td className="py-2.5 px-3 text-right">{formatMetric(row.ece)}</td>
                  <td className="py-2.5 pl-3 text-right">{formatMetric(row.log_loss)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
}
