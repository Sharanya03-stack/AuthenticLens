import React, { useState } from 'react';
import {
  ChartNoAxesCombined,
  FileCheck,
  Gauge,
  History,
  LayoutDashboard,
  Menu,
  Microscope,
  ScanSearch,
  Workflow,
  X,
} from 'lucide-react';
import type { AnalysisReport, HealthResponse } from '../types/api';
import { BrandMark } from './BrandMark';

export type NavPage =
  | 'dashboard'
  | 'analyze'
  | 'quality'
  | 'adaptive'
  | 'forensics'
  | 'report'
  | 'history'
  | 'evaluation';

interface LayoutProps {
  activePage: NavPage;
  onNavigate: (page: NavPage) => void;
  health: HealthResponse | null;
  healthError: string | null;
  activeReport: AnalysisReport | null;
  children: React.ReactNode;
}

const NAV_ITEMS: {
  id: NavPage;
  label: string;
  pageTitle: string;
  description: string;
  icon: typeof LayoutDashboard;
}[] = [
  {
    id: 'dashboard',
    label: 'Overview',
    pageTitle: 'Overview',
    description: 'Monitor media analysis activity and forensic detection results.',
    icon: LayoutDashboard,
  },
  {
    id: 'analyze',
    label: 'Media Analysis',
    pageTitle: 'Media Analysis',
    description: 'Upload images or videos for quality-aware forensic authenticity evaluation.',
    icon: ScanSearch,
  },
  {
    id: 'quality',
    label: 'Quality Intelligence',
    pageTitle: 'Quality Intelligence',
    description: 'Inspect objective resolution, sharpness, compression, and temporal signal metrics.',
    icon: Gauge,
  },
  {
    id: 'adaptive',
    label: 'Adaptive Engine',
    pageTitle: 'Adaptive Detection Engine',
    description: 'Detection routes are selected according to available media quality and supported modalities.',
    icon: Workflow,
  },
  {
    id: 'forensics',
    label: 'Forensic Workspace',
    pageTitle: 'Forensic Workspace',
    description: 'Examine visual attribution maps, 2D FFT spectra, facial landmarks, motion, and audio.',
    icon: Microscope,
  },
  {
    id: 'report',
    label: 'Detection Reports',
    pageTitle: 'Detection Reports',
    description: 'Review calibrated verdict summaries, module evidence, limitations, and exports.',
    icon: FileCheck,
  },
  {
    id: 'history',
    label: 'Analysis History',
    pageTitle: 'Analysis History',
    description: 'Search, filter, inspect, export, or remove previously analyzed cases.',
    icon: History,
  },
  {
    id: 'evaluation',
    label: 'Model Evaluation',
    pageTitle: 'Model Evaluation',
    description: 'Benchmark dataset provenance and Fixed vs Quality-Aware Adaptive performance.',
    icon: ChartNoAxesCombined,
  },
];

export const Layout: React.FC<LayoutProps> = ({
  activePage,
  onNavigate,
  health,
  healthError,
  activeReport,
  children,
}) => {
  const [mobileOpen, setMobileOpen] = useState(false);

  const registry = health?.models_registry ?? (health ? [health.model] : []);
  const readyCount = registry.filter((m) => m.status === 'READY').length;
  const currentMeta = NAV_ITEMS.find((n) => n.id === activePage) ?? NAV_ITEMS[0];

  const SidebarContent = (
    <div className="flex h-full flex-col justify-between bg-graphite-900 text-ivory-100">
      <div className="overflow-y-auto">
        {/* Brand Header */}
        <div className="border-b border-graphite-700 px-5 py-5">
          <div className="flex items-center gap-3">
            <BrandMark size={28} className="shrink-0" />
            <div className="min-w-0">
              <div className="text-[15px] font-semibold tracking-[-0.015em] text-ivory-50 leading-tight">
                AuthenticLens
              </div>
              <div className="text-[11px] text-muted-400 leading-tight mt-0.5 truncate">
                Digital Media Forensics
              </div>
            </div>
          </div>
        </div>

        {/* Navigation */}
        <nav className="space-y-0.5 px-3 py-4" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activePage === item.id;
            const hasCaseContext =
              activeReport !== null &&
              (item.id === 'quality' ||
                item.id === 'adaptive' ||
                item.id === 'forensics' ||
                item.id === 'report');

            return (
              <button
                key={item.id}
                type="button"
                onClick={() => {
                  onNavigate(item.id);
                  setMobileOpen(false);
                }}
                className={`relative flex w-full items-center justify-between rounded-md px-3 py-2.5 text-left text-[13.5px] font-medium transition-colors duration-150 ${
                  active
                    ? 'bg-copper-500/15 text-ivory-50'
                    : 'text-[#C9C7BF] hover:bg-graphite-800 hover:text-ivory-50'
                }`}
              >
                {active && (
                  <span
                    className="absolute inset-y-1.5 left-0 w-[3px] rounded-r bg-copper-500"
                    aria-hidden="true"
                  />
                )}
                <span className="flex items-center gap-3 min-w-0">
                  <Icon
                    className={`h-[17px] w-[17px] shrink-0 ${
                      active ? 'text-copper-500' : 'text-muted-400'
                    }`}
                    strokeWidth={1.75}
                  />
                  <span className="truncate">{item.label}</span>
                </span>
                {hasCaseContext && (
                  <span
                    className="h-1.5 w-1.5 rounded-full bg-copper-500 shrink-0"
                    title="Active case loaded"
                  />
                )}
              </button>
            );
          })}
        </nav>
      </div>

      {/* System Status Footer */}
      <div className="border-t border-graphite-700 px-4 py-4">
        <div className="rounded-md border border-graphite-700 bg-graphite-800/80 px-3.5 py-3 text-[11.5px] space-y-2">
          <div className="text-[10.5px] font-semibold uppercase tracking-[0.07em] text-muted-400">
            System Status
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#C9C7BF]">Backend API</span>
            <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-ivory-100">
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  health ? 'bg-[#6FA687]' : healthError ? 'bg-[#C46B6B]' : 'bg-muted-400'
                }`}
              />
              {health ? 'Connected' : healthError ? 'Offline' : 'Checking'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#C9C7BF]">Models Ready</span>
            <span className="font-mono text-[11px] text-ivory-100">
              {health ? `${readyCount} / ${registry.length}` : '—'}
            </span>
          </div>
          <div className="flex items-center justify-between">
            <span className="text-[#C9C7BF]">YuNet Face</span>
            <span className="font-mono text-[11px] text-ivory-100">
              {health ? (health.runtime.yunet_face_landmarks ? 'Active' : 'Fallback') : '—'}
            </span>
          </div>
        </div>
      </div>
    </div>
  );

  return (
    <div className="flex min-h-screen bg-ivory-100 text-graphite-900">
      {/* Desktop Fixed Sidebar (252px) */}
      <aside className="hidden lg:fixed lg:inset-y-0 lg:flex lg:w-[252px] lg:flex-col border-r border-graphite-700">
        {SidebarContent}
      </aside>

      {/* Mobile / Tablet Drawer */}
      {mobileOpen && (
        <div className="fixed inset-0 z-50 lg:hidden">
          <div
            className="fixed inset-0 bg-graphite-900/50"
            onClick={() => setMobileOpen(false)}
          />
          <aside className="fixed inset-y-0 left-0 z-10 w-[264px] border-r border-graphite-700">
            <button
              type="button"
              onClick={() => setMobileOpen(false)}
              className="absolute right-3 top-4 rounded p-1.5 text-muted-400 hover:bg-graphite-800 hover:text-ivory-50"
              aria-label="Close navigation menu"
            >
              <X className="h-4 w-4" />
            </button>
            {SidebarContent}
          </aside>
        </div>
      )}

      {/* Main Workspace */}
      <div className="flex min-w-0 flex-1 flex-col lg:pl-[252px]">
        <header className="sticky top-0 z-30 border-b border-stone-300 bg-ivory-50 px-5 py-4 sm:px-7 lg:px-8">
          <div className="flex items-center justify-between gap-4">
            <div className="flex items-center gap-3 min-w-0">
              <button
                type="button"
                onClick={() => setMobileOpen(true)}
                className="rounded-md border border-stone-300 bg-ivory-50 p-2 text-graphite-900 hover:bg-ivory-200 lg:hidden"
                aria-label="Open navigation menu"
              >
                <Menu className="h-4 w-4" />
              </button>
              <div className="min-w-0">
                <h1 className="text-[22px] sm:text-[26px] font-semibold leading-tight tracking-[-0.02em] text-graphite-900 truncate">
                  {currentMeta.pageTitle}
                </h1>
                <p className="hidden sm:block text-[13px] text-muted-500 mt-0.5 truncate">
                  {currentMeta.description}
                </p>
              </div>
            </div>

            <div className="flex items-center gap-3 shrink-0">
              {activeReport && activePage !== 'analyze' && (
                <button
                  type="button"
                  onClick={() => onNavigate('report')}
                  className="hidden xl:inline-flex items-center gap-2 rounded-md border border-stone-300 bg-ivory-100 px-3 py-1.5 text-[12px] text-graphite-900 transition-colors hover:bg-ivory-200"
                  title={`Active case: ${activeReport.filename}`}
                >
                  <span className="text-muted-500">Active Case</span>
                  <span className="max-w-[160px] truncate font-mono font-medium">
                    {activeReport.filename}
                  </span>
                </button>
              )}
              <button
                type="button"
                onClick={() => onNavigate('analyze')}
                className="btn-primary"
              >
                <ScanSearch className="h-4 w-4" strokeWidth={1.75} />
                <span>New Analysis</span>
              </button>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-[1380px] flex-1 px-5 py-6 sm:px-7 lg:px-8 lg:py-8">
          {healthError && (
            <div className="mb-6 rounded-lg border border-semantic-fakeBorder bg-semantic-fakeBg px-4 py-3 text-[13.5px] text-semantic-fakeText">
              <strong className="font-semibold">Backend Connection Unavailable:</strong> {healthError}.
              Ensure the FastAPI service is running at{' '}
              <code className="font-mono text-[12px]">http://127.0.0.1:8000</code>.
            </div>
          )}
          {children}
        </main>
      </div>
    </div>
  );
};
