import { Bar, BarChart, CartesianGrid, Legend, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { MetricCard } from '../components/MetricCard';
import { StatusBadge } from '../components/StatusBadge';
import { PHASE8_VALIDATION_COMPARISON } from '../config/constants';

export function CalibrationInsightsPage() {
  const baseline = PHASE8_VALIDATION_COMPARISON[0];
  const calibrated = PHASE8_VALIDATION_COMPARISON[2];

  const errorChartData = [
    { metric: 'ECE (15 bins)', Baseline: baseline.ece, Calibrated: calibrated.ece },
    { metric: 'Brier Score', Baseline: baseline.brier_score, Calibrated: calibrated.brier_score },
    { metric: 'Log Loss / NLL', Baseline: baseline.log_loss, Calibrated: calibrated.log_loss },
  ];

  const highConfErrorData = [
    { threshold: 'conf >= 0.90', Baseline: 359, Calibrated: 204 },
    { threshold: 'conf >= 0.95', Baseline: 314, Calibrated: 14 },
    { threshold: 'conf >= 0.99', Baseline: 219, Calibrated: 0 },
  ];

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <h2 className="text-2xl font-semibold tracking-tight text-slate-100">
            Calibration Insights (Phase 8)
          </h2>
          <p className="mt-1 text-sm text-slate-400">
            Post-hoc temperature scaling and threshold optimization measured on 4,956 IMDb validation reviews.
          </p>
        </div>
        <StatusBadge tone="indigo">Validation-Set Results</StatusBadge>
      </div>

      <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Original Temperature" value="1.0000" subtext="Uncalibrated baseline logits" accent="slate" />
        <MetricCard label="Calibrated Temperature" value="2.193095" subtext="Minimized validation NLL" />
        <MetricCard label="Original Threshold" value="0.50" subtext="Default argmax boundary" accent="slate" />
        <MetricCard label="Optimized Threshold" value="0.43" subtext="Maximized validation F1 (0.9172)" accent="emerald" />
      </div>

      <div className="grid gap-4 sm:grid-cols-3">
        <MetricCard label="ECE (15 Bins)" value="0.0754 → 0.0525" subtext="-0.0230 (-30.4% calibration error)" accent="emerald" />
        <MetricCard label="Brier Score" value="0.0790 → 0.0692" subtext="-0.0098 improvement" accent="emerald" />
        <MetricCard label="Log Loss / NLL" value="0.3761 → 0.2454" subtext="-0.1307 (-34.7% improvement)" accent="emerald" />
      </div>

      <div className="grid gap-6 lg:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="text-base font-semibold text-slate-100">
            Calibration Error & Proper Scoring Metrics
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">Lower is better (validation set, n = 4,956)</p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={errorChartData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="metric" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 12 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 8 }} />
                <Legend />
                <Bar dataKey="Baseline" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Calibrated" fill="#10b981" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5">
          <h3 className="text-base font-semibold text-slate-100">
            High-Confidence Incorrect Predictions
          </h3>
          <p className="mt-0.5 text-xs text-slate-400">Overconfident error reduction after T = 2.1931</p>
          <div className="mt-4 h-64 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={highConfErrorData}>
                <CartesianGrid strokeDasharray="3 3" stroke="#1e293b" />
                <XAxis dataKey="threshold" tick={{ fill: '#cbd5e1', fontSize: 12 }} />
                <YAxis tick={{ fill: '#94a3b8', fontSize: 12 }} />
                <Tooltip contentStyle={{ backgroundColor: '#0f172a', borderColor: '#334155', borderRadius: 8 }} />
                <Legend />
                <Bar dataKey="Baseline" fill="#f43f5e" radius={[4, 4, 0, 0]} />
                <Bar dataKey="Calibrated" fill="#6366f1" radius={[4, 4, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      <div className="grid gap-6 md:grid-cols-2">
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 text-sm leading-relaxed text-slate-300">
          <h3 className="text-base font-semibold text-slate-100">How Temperature Scaling Works</h3>
          <p className="mt-2">
            Fine-tuned BERT logits <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">z</code> are divided by scalar temperature <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">T = 2.193095</code> before softmax: <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">softmax(z / T)</code>. This softens overconfident probabilities (mean confidence <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">0.9876 → 0.9256</code>) without altering BERT weights or argmax ranking.
          </p>
        </div>
        <div className="rounded-xl border border-slate-800 bg-slate-900/70 p-5 text-sm leading-relaxed text-slate-300">
          <h3 className="text-base font-semibold text-slate-100">How Threshold Optimization Works</h3>
          <p className="mt-2">
            Sweeping thresholds from <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">0.10</code> to <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">0.90</code> on calibrated validation probabilities selected <code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">0.43</code> for maximum validation F1 (<code className="rounded bg-slate-800 px-1.5 py-0.5 text-xs">0.9154 → 0.9172</code>), trading a small precision shift for higher recall without changing probability calibration.
          </p>
        </div>
      </div>
    </div>
  );
}
