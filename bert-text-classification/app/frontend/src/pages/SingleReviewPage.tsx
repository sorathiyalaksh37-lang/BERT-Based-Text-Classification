import { useState } from 'react';
import { AlertCircle, Lightbulb, Loader2, Sparkles } from 'lucide-react';
import { ExplanationPanel } from '../components/ExplanationPanel';
import { PredictionResultCard } from '../components/PredictionResultCard';
import { APP_CONFIG } from '../config/constants';
import { explainReview, extractApiError, predictSingleReview } from '../services/api';
import type { ExplainResponse, PredictionResult } from '../types/sentiment';

interface SingleReviewPageProps {
  onRecordHistory: (text: string, result: PredictionResult) => void;
}

const SAMPLE_REVIEWS = [
  {
    label: 'Positive Sample',
    text: 'I absolutely loved this movie. The acting was excellent and the story was wonderful.',
  },
  {
    label: 'Negative Sample',
    text: 'This movie was terrible. The acting was boring and the story was disappointing.',
  },
  {
    label: 'Mixed Sample',
    text: 'It had a few decent moments and strong cinematography, though the pacing dragged in the second half.',
  },
];

export function SingleReviewPage({ onRecordHistory }: SingleReviewPageProps) {
  const [text, setText] = useState('');
  const [compareModes, setCompareModes] = useState(true);
  const [useCalibration, setUseCalibration] = useState(true);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [calibratedResult, setCalibratedResult] = useState<PredictionResult | null>(null);
  const [baselineResult, setBaselineResult] = useState<PredictionResult | null>(null);
  const [explanation, setExplanation] = useState<ExplainResponse | null>(null);
  const [explainLoading, setExplainLoading] = useState(false);
  const [explainError, setExplainError] = useState<string | null>(null);

  const charCount = text.length;
  const isTooLong = charCount > APP_CONFIG.maxTextChars;
  const canSubmit = text.trim().length > 0 && !isTooLong && !loading;

  async function handleAnalyze(e: React.FormEvent) {
    e.preventDefault();
    if (!canSubmit) return;

    setLoading(true);
    setError(null);
    setCalibratedResult(null);
    setBaselineResult(null);
    setExplanation(null);
    setExplainError(null);

    try {
      if (compareModes) {
        const [cal, base] = await Promise.all([
          predictSingleReview({ text, use_calibration: true }),
          predictSingleReview({ text, use_calibration: false }),
        ]);
        setCalibratedResult(cal);
        setBaselineResult(base);
        onRecordHistory(text, cal);
      } else {
        const res = await predictSingleReview({ text, use_calibration: useCalibration });
        if (useCalibration) {
          setCalibratedResult(res);
        } else {
          setBaselineResult(res);
        }
        onRecordHistory(text, res);
      }
    } catch (err) {
      setError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  }

  async function handleExplain() {
    if (!canSubmit || explainLoading) return;
    setExplainLoading(true);
    setExplainError(null);
    try {
      const targetCal = compareModes ? true : useCalibration;
      const exp = await explainReview({
        text,
        use_calibration: targetCal,
        method: 'integrated_gradients',
      });
      setExplanation(exp);
    } catch (err) {
      setExplainError(extractApiError(err));
    } finally {
      setExplainLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold tracking-tight text-slate-100">
          Single Review Analyzer
        </h2>
        <p className="mt-1 text-sm text-slate-400">
          Analyze a movie review using the cached FastAPI BERT service with optional baseline vs. calibrated comparison.
        </p>
      </div>

      <form
        onSubmit={handleAnalyze}
        className="rounded-xl border border-slate-800 bg-slate-900/70 p-5"
      >
        <div className="flex flex-wrap items-center justify-between gap-2">
          <label htmlFor="review-input" className="text-sm font-medium text-slate-200">
            Movie Review Text
          </label>
          <div className="flex flex-wrap gap-2">
            {SAMPLE_REVIEWS.map((sample) => (
              <button
                key={sample.label}
                type="button"
                onClick={() => setText(sample.text)}
                className="rounded-md border border-slate-700 bg-slate-800/80 px-2.5 py-1 text-xs text-slate-300 hover:border-indigo-500/50 hover:text-indigo-300"
              >
                {sample.label}
              </button>
            ))}
          </div>
        </div>

        <textarea
          id="review-input"
          rows={6}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Paste or write an IMDb-style movie review here..."
          className="mt-3 w-full rounded-lg border border-slate-800 bg-slate-950/80 p-3.5 text-sm text-slate-100 placeholder-slate-500 focus:border-indigo-500 focus:outline-none"
        />

        <div className="mt-3 flex flex-wrap items-center justify-between gap-4">
          <div className="flex flex-wrap items-center gap-4 text-xs">
            <span className={isTooLong ? 'text-rose-400' : 'text-slate-400'}>
              {charCount.toLocaleString()} / {APP_CONFIG.maxTextChars.toLocaleString()} characters
            </span>

            <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
              <input
                type="checkbox"
                checked={compareModes}
                onChange={(e) => setCompareModes(e.target.checked)}
                className="rounded border-slate-700 bg-slate-900 text-indigo-500"
              />
              Compare Calibrated vs. Baseline
            </label>

            {!compareModes && (
              <label className="inline-flex cursor-pointer items-center gap-2 text-slate-300">
                <input
                  type="checkbox"
                  checked={useCalibration}
                  onChange={(e) => setUseCalibration(e.target.checked)}
                  className="rounded border-slate-700 bg-slate-900 text-indigo-500"
                />
                Use Calibration (T=2.1931, thr=0.43)
              </label>
            )}
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              type="submit"
              disabled={!canSubmit}
              className="inline-flex items-center gap-2 rounded-lg bg-indigo-600 px-4 py-2 text-sm font-medium text-white shadow hover:bg-indigo-500 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Sparkles className="h-4 w-4" />}
              {loading ? 'Analyzing...' : 'Analyze Sentiment'}
            </button>
            <button
              type="button"
              onClick={() => void handleExplain()}
              disabled={!canSubmit || explainLoading}
              className="inline-flex items-center gap-2 rounded-lg border border-indigo-500/40 bg-indigo-500/10 px-4 py-2 text-sm font-medium text-indigo-300 hover:bg-indigo-500/20 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {explainLoading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Lightbulb className="h-4 w-4" />}
              {explainLoading ? 'Explaining...' : 'Explain Prediction'}
            </button>
          </div>
        </div>
      </form>

      {error && (
        <div className="flex items-start gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <p>{error}</p>
        </div>
      )}

      {(calibratedResult || baselineResult) && (
        <div className="space-y-4">
          {calibratedResult && baselineResult && (
            <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-indigo-500/25 bg-indigo-500/5 px-4 py-3 text-xs text-slate-300">
              <span>
                Probability Sum Check:{' '}
                <strong className="text-slate-100">
                  {((calibratedResult.positive_probability + calibratedResult.negative_probability) * 100).toFixed(2)}%
                </strong>
              </span>
              <span>
                Confidence Adjustment (Baseline → Calibrated):{' '}
                <strong className="text-indigo-300">
                  {(baselineResult.confidence * 100).toFixed(2)}% → {(calibratedResult.confidence * 100).toFixed(2)}%
                </strong>
              </span>
              <span>
                Predicted Class:{' '}
                <strong className="text-slate-100">
                  {calibratedResult.sentiment === baselineResult.sentiment
                    ? `Agreed (${calibratedResult.sentiment})`
                    : `Shifted (${baselineResult.sentiment} → ${calibratedResult.sentiment})`}
                </strong>
              </span>
            </div>
          )}
          <div className={`grid gap-6 ${calibratedResult && baselineResult ? 'lg:grid-cols-2' : ''}`}>
            {calibratedResult && (
              <PredictionResultCard
                title="Calibrated BERT (T=2.1931, thr=0.43)"
                result={calibratedResult}
              />
            )}
            {baselineResult && (
              <PredictionResultCard
                title="Baseline BERT (T=1.0, thr=0.50)"
                result={baselineResult}
              />
            )}
          </div>
        </div>
      )}

      {explainError && (
        <div className="flex items-start gap-3 rounded-xl border border-rose-500/30 bg-rose-500/10 p-4 text-sm text-rose-200">
          <AlertCircle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <p>{explainError}</p>
        </div>
      )}

      {explanation && <ExplanationPanel explanation={explanation} />}
    </div>
  );
}
