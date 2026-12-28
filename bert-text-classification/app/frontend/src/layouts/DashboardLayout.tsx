import { useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import {
  Activity,
  BarChart3,
  BookOpen,
  History,
  Layers,
  Menu,
  MessageSquareText,
  RefreshCw,
  Sparkles,
  X,
} from 'lucide-react';
import type { HealthStatus } from '../types/sentiment';
import { StatusBadge } from '../components/StatusBadge';

interface DashboardLayoutProps {
  health: HealthStatus | null;
  loadingHealth: boolean;
  onRefreshHealth: () => void;
}

const NAV_ITEMS = [
  { to: '/', label: 'Dashboard', icon: Activity },
  { to: '/analyze', label: 'Single Review Analyzer', icon: MessageSquareText },
  { to: '/batch', label: 'Batch Analyzer', icon: Layers },
  { to: '/calibration', label: 'Calibration Insights', icon: BarChart3 },
  { to: '/history', label: 'Prediction History', icon: History },
  { to: '/about', label: 'About Model', icon: BookOpen },
];

export function DashboardLayout({
  health,
  loadingHealth,
  onRefreshHealth,
}: DashboardLayoutProps) {
  const [mobileOpen, setMobileOpen] = useState(false);

  const navContent = (
    <nav className="mt-6 flex-1 space-y-1 px-3">
      {NAV_ITEMS.map(({ to, label, icon: Icon }) => (
        <NavLink
          key={to}
          to={to}
          end={to === '/'}
          onClick={() => setMobileOpen(false)}
          className={({ isActive }) =>
            `flex items-center gap-3 rounded-lg px-3 py-2.5 text-sm font-medium transition-colors ${
              isActive
                ? 'bg-indigo-500/15 text-indigo-300 border border-indigo-500/30'
                : 'text-slate-400 hover:bg-slate-800/70 hover:text-slate-200 border border-transparent'
            }`
          }
        >
          <Icon className="h-4 w-4 shrink-0" />
          <span>{label}</span>
        </NavLink>
      ))}
    </nav>
  );

  const isConnected = health?.status === 'ok';

  return (
    <div className="flex min-h-screen bg-slate-950 text-slate-100">
      {/* Desktop Sidebar */}
      <aside className="hidden w-64 shrink-0 flex-col border-r border-slate-800/80 bg-slate-900/60 lg:flex">
        <div className="flex h-16 items-center gap-2.5 border-b border-slate-800/80 px-5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600 text-white shadow">
            <Sparkles className="h-4 w-4" />
          </div>
          <div>
            <p className="text-sm font-semibold tracking-tight text-slate-100">BERT Sentiment</p>
            <p className="text-[11px] text-slate-400">Calibrated IMDb Analytics</p>
          </div>
        </div>
        {navContent}
        <div className="border-t border-slate-800/80 p-4 text-xs text-slate-400">
          <p>Model: <span className="text-slate-200">bert-base-uncased</span></p>
          <p className="mt-1">T = 2.1931 · Threshold = 0.43</p>
        </div>
      </aside>

      {/* Mobile Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-40 flex lg:hidden">
          <div className="fixed inset-0 bg-slate-950/80" onClick={() => setMobileOpen(false)} />
          <aside className="relative z-50 flex w-64 flex-col border-r border-slate-800 bg-slate-900">
            <div className="flex h-16 items-center justify-between border-b border-slate-800 px-4">
              <span className="text-sm font-semibold text-slate-100">BERT Sentiment</span>
              <button
                type="button"
                onClick={() => setMobileOpen(false)}
                className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800"
              >
                <X className="h-5 w-5" />
              </button>
            </div>
            {navContent}
          </aside>
        </div>
      )}

      {/* Main Content */}
      <div className="flex min-w-0 flex-1 flex-col">
        <header className="sticky top-0 z-20 flex h-16 items-center justify-between border-b border-slate-800/80 bg-slate-950/85 px-4 backdrop-blur sm:px-6">
          <div className="flex items-center gap-3">
            <button
              type="button"
              onClick={() => setMobileOpen(true)}
              className="rounded-lg border border-slate-800 p-2 text-slate-300 hover:bg-slate-800 lg:hidden"
              aria-label="Open navigation"
            >
              <Menu className="h-4 w-4" />
            </button>
            <h1 className="text-sm font-medium text-slate-300 sm:text-base">
              IMDb Sentiment Classification Console
            </h1>
          </div>

          <div className="flex items-center gap-3">
            <StatusBadge tone={isConnected ? 'emerald' : 'amber'}>
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  isConnected ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              {isConnected ? `API Ready (${health?.device ?? 'cpu'})` : 'Backend Offline'}
            </StatusBadge>
            <button
              type="button"
              onClick={onRefreshHealth}
              disabled={loadingHealth}
              className="inline-flex items-center gap-1.5 rounded-lg border border-slate-800 bg-slate-900 px-2.5 py-1.5 text-xs font-medium text-slate-300 hover:border-slate-700 hover:bg-slate-800 disabled:opacity-50"
            >
              <RefreshCw className={`h-3.5 w-3.5 ${loadingHealth ? 'animate-spin' : ''}`} />
              <span className="hidden sm:inline">Refresh</span>
            </button>
          </div>
        </header>

        <main className="mx-auto w-full max-w-6xl flex-1 p-4 sm:p-6">
          <Outlet />
        </main>
      </div>
    </div>
  );
}
