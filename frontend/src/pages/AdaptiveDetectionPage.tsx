import React from 'react';
import { ArrowRight, Check, ScanSearch, Workflow } from 'lucide-react';
import type { AnalysisReport } from '../types/api';
import { ModuleStatusBadge, QualityBadge } from '../components/StatusBadge';
import { EmptyState } from '../components/EmptyState';
import type { NavPage } from '../components/Layout';

interface AdaptiveDetectionPageProps {
  report: AnalysisReport | null;
  onNavigate: (page: NavPage) => void;
}

const FLOW_NODES = [
  'Media Input',
  'Quality Assessment',
  'Adaptive Decision Engine',
  'Selected Forensic Modules',
  'Evidence Fusion',
  'Final Assessment',
];

const ROUTE_SPECS = [
  {
    tier: 'HIGH',
    routeId: 'ROUTE_HQ_VISUAL_FREQUENCY',
    title: 'Visual + Frequency Analysis',
    modules: [
      'Multi-Model Visual Classifiers (ViT + Swin)',
      '2D FFT Frequency-Domain Analysis',
      'YuNet Facial Landmark & Boundary Texture Analysis',
    ],
    description:
      'Preserved high-frequency detail enables direct visual texture inspection, spectral analysis, and facial artifact checks.',
  },
  {
    tier: 'MEDIUM',
    routeId: 'ROUTE_MQ_HYBRID_CONSISTENCY',
    title: 'Hybrid Visual + Temporal Consistency',
    modules: [
      'Calibrated Visual Classifiers',
      'Frame / Spatial Patch Consistency',
      'Blockiness-Gated Frequency & Facial Check',
    ],
    description:
      'Combines calibrated visual classification with inter-frame or spatial consistency and conditionally gates frequency analysis.',
  },
  {
    tier: 'LOW',
    routeId: 'ROUTE_LQ_TEMPORAL_BEHAVIORAL',
    title: 'Temporal + Behavioural Analysis',
    modules: [
      'Farneback Optical-Flow & Motion Smoothness',
      'Behavioural & Facial Tracking',
      'Audio Spectrogram / Wav2Vec2 + Dampened Visual Reference',
    ],
    description:
      'Bypasses unreliable spectral cues on heavily degraded media in favor of optical-flow dynamics, facial tracking, and audio forensics.',
  },
];

export const AdaptiveDetectionPage: React.FC<AdaptiveDetectionPageProps> = ({
  report,
  onNavigate,
}) => {
  if (!report) {
    return (
      <div className="space-y-6">
        <EmptyState
          icon={Workflow}
          title="No Adaptive Routing Decision Loaded"
          description="Submit an image or video in Media Analysis to inspect how AuthenticLens evaluates signal quality and dynamically selects specialized forensic modules."
          actions={
            <button type="button" onClick={() => onNavigate('analyze')} className="btn-primary">
              <ScanSearch className="h-4 w-4" />
              Run Media Analysis
            </button>
          }
        />

        <div className="grid grid-cols-1 gap-4 lg:grid-cols-3">
          {ROUTE_SPECS.map((spec) => (
            <div key={spec.routeId} className="surface-card p-5 space-y-3">
              <span className="font-mono text-[11px] font-semibold uppercase tracking-wider text-copper-600">
                {spec.tier} QUALITY ROUTE
              </span>
              <h3 className="card-heading">{spec.title}</h3>
              <p className="text-[13px] text-muted-600 leading-relaxed">{spec.description}</p>
              <ul className="space-y-1.5 border-t border-stone-200 pt-3 text-[12.5px] text-graphite-900">
                {spec.modules.map((m) => (
                  <li key={m} className="flex items-start gap-2">
                    <span className="mt-1.5 h-1.5 w-1.5 rounded-full bg-copper-500 shrink-0" />
                    <span>{m}</span>
                  </li>
                ))}
              </ul>
            </div>
          ))}
        </div>
      </div>
    );
  }

  const a = report.adaptive_decision;
  const q = report.quality_assessment;
  const modalities = a.available_modalities ?? ['VISUAL'];
  const skippedCount = a.module_executions.filter((m) => m.status === 'SKIPPED').length;
  const unavailableCount = a.module_executions.filter(
    (m) => m.status === 'NOT_AVAILABLE' || m.status === 'FAILED'
  ).length;

  return (
    <div className="space-y-6">
      {/* Technical Architecture Flow Visualization */}
      <section className="surface-card p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="card-heading">Adaptive Execution Flow</h2>
          <span className="font-mono text-[11.5px] text-muted-500">
            {report.filename} · {q.resolution_width}×{q.resolution_height}
          </span>
        </div>

        <div className="flex flex-col gap-2 lg:flex-row lg:items-center lg:justify-between">
          {FLOW_NODES.map((node, idx) => {
            const isDecisionNode = idx === 2;
            return (
              <React.Fragment key={node}>
                <div
                  className={`flex-1 rounded-md border px-3 py-2.5 text-center text-[12px] font-medium ${
                    isDecisionNode
                      ? 'border-copper-500 bg-graphite-900 text-ivory-50'
                      : 'border-stone-300 bg-ivory-100/75 text-graphite-900'
                  }`}
                >
                  <div
                    className={`font-mono text-[10px] ${
                      isDecisionNode ? 'text-copper-100' : 'text-muted-500'
                    }`}
                  >
                    STEP 0{idx + 1}
                  </div>
                  <div className="mt-0.5 leading-snug">{node}</div>
                </div>
                {idx < FLOW_NODES.length - 1 && (
                  <ArrowRight className="mx-auto h-4 w-4 rotate-90 text-muted-400 shrink-0 lg:mx-0 lg:rotate-0" />
                )}
              </React.Fragment>
            );
          })}
        </div>
      </section>

      {/* Selected Route Summary */}
      <section className="surface-card p-6 space-y-5">
        <div className="flex flex-col gap-4 lg:flex-row lg:items-start lg:justify-between">
          <div className="space-y-2">
            <div className="flex flex-wrap items-center gap-2">
              <QualityBadge tier={a.input_quality} />
              <span className="rounded border border-stone-300 bg-ivory-100 px-2 py-0.5 font-mono text-[11px] font-medium text-graphite-900">
                {a.route_id}
              </span>
              <span className="rounded border border-stone-300 bg-ivory-100 px-2 py-0.5 font-mono text-[11px] text-muted-600">
                {a.processing_status}
              </span>
            </div>
            <h2 className="section-heading">{a.route_name}</h2>
            <p className="max-w-4xl text-[13.5px] text-muted-600 leading-relaxed">
              {a.selection_reason}
            </p>
            <div className="flex flex-wrap items-center gap-2 pt-1">
              <span className="text-[12px] text-muted-500">Available Modalities:</span>
              {modalities.map((mod) => (
                <span
                  key={mod}
                  className="rounded border border-stone-300 bg-ivory-50 px-2 py-0.5 font-mono text-[11px] text-graphite-900"
                >
                  {mod}
                </span>
              ))}
            </div>
          </div>

          <div className="grid grid-cols-3 gap-2.5 shrink-0 text-center">
            <div className="surface-inset px-3.5 py-2.5">
              <div className="font-mono text-[18px] font-semibold text-graphite-900">
                {a.activated_modules.length}
              </div>
              <div className="text-[11px] text-muted-500">Activated</div>
            </div>
            <div className="surface-inset px-3.5 py-2.5">
              <div className="font-mono text-[18px] font-semibold text-muted-600">{skippedCount}</div>
              <div className="text-[11px] text-muted-500">Skipped</div>
            </div>
            <div className="surface-inset px-3.5 py-2.5">
              <div className="font-mono text-[18px] font-semibold text-muted-600">
                {unavailableCount}
              </div>
              <div className="text-[11px] text-muted-500">Unavailable</div>
            </div>
          </div>
        </div>

        {/* Route Comparison Matrix */}
        <div className="grid grid-cols-1 gap-3 md:grid-cols-3">
          {ROUTE_SPECS.map((spec) => {
            const selected = spec.routeId === a.route_id;
            return (
              <div
                key={spec.routeId}
                className={`rounded-md border p-4 ${
                  selected
                    ? 'border-copper-500 bg-copper-50/50'
                    : 'border-stone-200 bg-ivory-100/50 opacity-65'
                }`}
              >
                <div className="flex items-center justify-between mb-1.5">
                  <span className="font-mono text-[11px] font-semibold text-graphite-900">
                    {spec.tier} QUALITY
                  </span>
                  {selected ? (
                    <span className="inline-flex items-center gap-1 font-mono text-[11px] font-semibold text-copper-700">
                      <Check className="h-3.5 w-3.5" /> SELECTED
                    </span>
                  ) : (
                    <span className="font-mono text-[10.5px] text-muted-500">BYPASSED</span>
                  )}
                </div>
                <p className="text-[14px] font-semibold text-graphite-900">{spec.title}</p>
                <p className="mt-1 text-[12px] text-muted-600 leading-relaxed">{spec.description}</p>
              </div>
            );
          })}
        </div>
      </section>

      {/* Module Execution & Routing Audit Log */}
      <section className="surface-card overflow-hidden">
        <div className="border-b border-stone-200 px-6 py-4">
          <h2 className="card-heading">Module Execution &amp; Reliability Audit</h2>
          <p className="mt-0.5 text-[12.5px] text-muted-500">
            Exact routing reason, availability status, reliability score, and measured telemetry for each module
          </p>
        </div>

        <div className="divide-y divide-stone-200">
          {a.module_executions.map((mod) => {
            const rel = mod.reliability_score ?? 0;
            const metricEntries = Object.entries(mod.metrics).filter(
              ([, v]) => v !== null && v !== undefined && typeof v !== 'object'
            );

            return (
              <div key={mod.module_id} className="p-5 space-y-3">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2.5">
                    <span className="text-[14px] font-semibold text-graphite-900">
                      {mod.module_name}
                    </span>
                    <span className="rounded border border-stone-300 bg-ivory-100 px-2 py-0.5 font-mono text-[10.5px] text-muted-600">
                      {mod.category}
                    </span>
                  </div>
                  <div className="flex items-center gap-3">
                    <span className="font-mono text-[11.5px] text-muted-600">
                      Reliability: {(rel * 100).toFixed(0)}%
                    </span>
                    <ModuleStatusBadge status={mod.status} />
                  </div>
                </div>

                <p className="text-[13px] text-graphite-900">{mod.summary}</p>
                <p className="text-[12px] text-muted-500">
                  <span className="font-medium text-muted-600">Routing rationale:</span>{' '}
                  {mod.selection_reason}
                </p>

                {metricEntries.length > 0 && (
                  <div className="grid grid-cols-2 gap-2 pt-1 sm:grid-cols-3 lg:grid-cols-4">
                    {metricEntries.map(([k, v]) => (
                      <div key={k} className="surface-inset px-3 py-2">
                        <div className="font-mono text-[10.5px] text-muted-500 truncate">{k}</div>
                        <div
                          className="font-mono text-[12px] font-medium text-graphite-900 truncate"
                          title={String(v)}
                        >
                          {String(v)}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </section>

      <div className="flex flex-wrap justify-between gap-3">
        <button type="button" onClick={() => onNavigate('quality')} className="btn-secondary">
          Quality Intelligence
        </button>
        <div className="flex gap-2.5">
          <button type="button" onClick={() => onNavigate('forensics')} className="btn-secondary">
            Open Forensic Workspace
          </button>
          <button type="button" onClick={() => onNavigate('report')} className="btn-primary">
            <span>View Detection Report</span>
            <ArrowRight className="h-4 w-4" />
          </button>
        </div>
      </div>
    </div>
  );
};
