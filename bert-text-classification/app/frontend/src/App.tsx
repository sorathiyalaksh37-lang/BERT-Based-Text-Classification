import { Suspense, lazy } from 'react';
import { BrowserRouter, Navigate, Route, Routes } from 'react-router-dom';
import { useBackendStatus, usePredictionHistory } from './hooks/useSentimentApp';
import { DashboardLayout } from './layouts/DashboardLayout';

const DashboardPage = lazy(() =>
  import('./pages/DashboardPage').then((m) => ({ default: m.DashboardPage }))
);
const SingleReviewPage = lazy(() =>
  import('./pages/SingleReviewPage').then((m) => ({ default: m.SingleReviewPage }))
);
const BatchAnalyzerPage = lazy(() =>
  import('./pages/BatchAnalyzerPage').then((m) => ({ default: m.BatchAnalyzerPage }))
);
const CalibrationInsightsPage = lazy(() =>
  import('./pages/CalibrationInsightsPage').then((m) => ({ default: m.CalibrationInsightsPage }))
);
const HistoryPage = lazy(() =>
  import('./pages/HistoryPage').then((m) => ({ default: m.HistoryPage }))
);
const AboutModelPage = lazy(() =>
  import('./pages/AboutModelPage').then((m) => ({ default: m.AboutModelPage }))
);

function PageLoader() {
  return (
    <div className="flex h-48 items-center justify-center text-sm text-slate-400">
      Loading view...
    </div>
  );
}

export function App() {
  const { health, modelInfo, loading, error, refresh } = useBackendStatus();
  const { history, addEntry, clearHistory } = usePredictionHistory();

  return (
    <BrowserRouter>
      <Suspense fallback={<PageLoader />}>
        <Routes>
          <Route
            element={
              <DashboardLayout
                health={health}
                loadingHealth={loading}
                onRefreshHealth={() => void refresh()}
              />
            }
          >
            <Route
              path="/"
              element={
                <DashboardPage
                  health={health}
                  modelInfo={modelInfo}
                  history={history}
                  loading={loading}
                  error={error}
                />
              }
            />
            <Route
              path="/analyze"
              element={<SingleReviewPage onRecordHistory={addEntry} />}
            />
            <Route
              path="/batch"
              element={<BatchAnalyzerPage onRecordHistory={addEntry} />}
            />
            <Route path="/calibration" element={<CalibrationInsightsPage />} />
            <Route
              path="/history"
              element={<HistoryPage history={history} onClear={clearHistory} />}
            />
            <Route path="/about" element={<AboutModelPage />} />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Route>
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}

export default App;
