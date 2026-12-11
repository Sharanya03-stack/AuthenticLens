import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
} from 'recharts';
import {
  AlertCircle,
  CheckCircle2,
  Download,
  FileCheck,
  FileJson,
  FileText,
  HelpCircle,
  Info,
  Microscope,
  ScanSearch,
  ShieldAlert,
} from 'lucide-react';
import type { AnalysisReport } from '../types/api';
import { PredictionBadge, QualityBadge } from '../components/StatusBadge';
import { EmptyState } from '../components/EmptyState';
import { formatBytes, formatTimestamp, getDownloadReportUrl } from '../api/client';
import type { NavPage } from '../components/Layout';

interface DetectionReportPageProps {
  report: AnalysisReport | null;
  onNavigate: (page: NavPage) => void;
}

const TOOLTIP_STYLE = {
  backgroundColor: '#FAF9F5',
  borderColor: '#D8D5CC',
  borderRadius: '6px',
  color: '#202321',
  fontSize: '12px',
};

export const DetectionReportPage: React.FC<DetectionReportPageProps> = ({
  report,
  onNavigate,
}) => {
  if (!report) {
    return (
      <EmptyState
        icon={FileCheck}
        title="No Detection Report Loaded"
        description="Analyze a media file or choose a stored record from Analysis History to review verdict summaries, calibrated model outputs, structured forensic evidence, and exportable reports."
        actions={
          <>
            <button type="button" onClick={() => onNavigate('analyze')} className="btn-primary">
              <ScanSearch className="h-4 w-4" />
              Analyze Media
            </button>
            <button type="button" onClick={() => onNavigate('history')} className="btn-secondary">
              Browse History
            </button>
          </>
        }
      />
    );
  }

  const d = report.detection_result;
  const q = report.quality_assessment;
  const a = report.adaptive_decision;
  const fusion = d.fusion;
  const individualModels = d.individual_models ?? [];
  const xaiItems = report.forensic_artifacts?.explainability_items ?? [];

  const realPct = d.probabilities.REAL !== undefined ? d.probabilities.REAL * 100 : null;
  const fakePct = d.probabilities.DEEPFAKE !== undefined ? d.probabilities.DEEPFAKE * 100 : null;

  const frameChartData = d.frame_predictions.map((fp) => ({
    label: `F${fp.frame_index} (${fp.timestamp_seconds}s)`,
    deepfakePct: Number((fp.fake_probability * 100).toFixed(1)),
    realPct: Number((fp.real_probability * 100).toFixed(1)),
  }));

  const verdictAccentBorder = !d.inference_available
    ? 'border-l-stone-400'
    : d.prediction === 'INCONCLUSIVE'
    ? 'border-l-semantic-inconclusiveText'
    : d.prediction === 'DEEPFAKE'
    ? 'border-l-semantic-fakeText'
    : 'border-l-semantic-realText';

  return (
    <div className="space-y-6">
      {/* Report Header & Export Bar */}
      <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
        <div className="min-w-0">
          <div className="font-mono text-[11.5px] text-muted-500">
            CASE {report.analysis_id} · {formatTimestamp(report.created_at)}
          </div>
          <h2 className="section-heading truncate mt-0.5">{report.filename}</h2>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate('forensics')}
            className="btn-secondary"
          >
            <Microscope className="h-4 w-4" />
            <span>Forensic Workspace</span>
          </button>
          <a
            href={getDownloadReportUrl(report.analysis_id, 'json')}
            download
            className="btn-secondary"
          >
            <FileJson className="h-4 w-4" />
            <span>Export JSON</span>
            <Download className="h-3.5 w-3.5" />
          </a>
          <a
            href={getDownloadReportUrl(report.analysis_id, 'markdown')}
            download
            className="btn-primary"
          >
            <FileText className="h-4 w-4" />
            <span>Export Markdown</span>
            <Download className="h-3.5 w-3.5" />
          </a>
        </div>
      </div>

      {/* Verdict Summary Panel */}
      <section className={`surface-card border-l-4 ${verdictAccentBorder} p-6`}>
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-center">
          <div className="lg:col-span-8 space-y-4">
            <div className="flex flex-wrap items-center gap-2.5">
              {!d.inference_available ? (
                <AlertCircle className="h-5 w-5 text-muted-500" />
              ) : d.prediction === 'INCONCLUSIVE' ? (
                <HelpCircle className="h-5 w-5 text-semantic-inconclusiveText" />
              ) : d.prediction === 'DEEPFAKE' ? (
                <ShieldAlert className="h-5 w-5 text-semantic-fakeText" />
              ) : (
                <CheckCircle2 className="h-5 w-5 text-semantic-realText" />
              )}
              <PredictionBadge prediction={d.prediction} />
              <QualityBadge tier={q.quality_classification} />
              <span className="font-mono text-[11.5px] text-muted-500">
                {(report.processing_time_ms / 1000).toFixed(2)}s
              </span>
            </div>

            {d.inference_available && d.confidence !== null ? (
              <div className="space-y-3">
                <div className="flex flex-wrap items-baseline gap-5">
                  <div>
                    <span className="text-[12.5px] text-muted-500 mr-2">
                      {d.prediction === 'INCONCLUSIVE' ? 'Peak Score' : 'Calibrated Confidence'}
                    </span>
                    <span className="font-mono text-[28px] font-semibold text-graphite-900 tabular-nums">
                      {(d.confidence * 100).toFixed(2)}%
                    </span>
                  </div>
                  {fusion && (
                    <span className="font-mono text-[12px] text-muted-600">
                      Effective Reliability: {(fusion.effective_reliability * 100).toFixed(0)}%
                    </span>
                  )}
                </div>

                {realPct !== null && fakePct !== null && (
                  <div className="max-w-lg space-y-1.5">
                    <div className="flex justify-between font-mono text-[11.5px]">
                      <span className="text-semantic-realText">REAL: {realPct.toFixed(1)}%</span>
                      <span className="text-semantic-fakeText">DEEPFAKE: {fakePct.toFixed(1)}%</span>
                    </div>
                    <div className="flex h-2 w-full overflow-hidden rounded-sm bg-stone-200">
                      <div className="bg-[#3D7A5A]" style={{ width: `${realPct}%` }} />
                      <div className="bg-[#A84646]" style={{ width: `${fakePct}%` }} />
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="surface-inset p-4 text-[13px] text-graphite-900">
                <p className="font-semibold">Detection Prediction Unavailable</p>
                <p className="mt-1 text-muted-600">{d.model_info.message}</p>
              </div>
            )}

            <p className="text-[13px] text-muted-600 leading-relaxed">{d.reliability_note}</p>
          </div>

          {report.preview_thumbnail_data_url && (
            <div className="lg:col-span-4 flex justify-center lg:justify-end">
              <div className="overflow-hidden rounded-md border border-stone-300 bg-graphite-900 max-w-[260px]">
                <img
                  src={report.preview_thumbnail_data_url}
                  alt={report.filename}
                  className="max-h-44 w-full object-cover"
                />
                <div className="flex justify-between bg-ivory-100 px-3 py-1.5 font-mono text-[11px] text-muted-600">
                  <span>{report.media_type.toUpperCase()}</span>
                  <span>{report.resolution}</span>
                </div>
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Analytical Aid Notice */}
      <div className="flex items-start gap-2.5 rounded-md border border-stone-300 bg-ivory-50 px-4 py-3 text-[12.5px] text-muted-600">
        <Info className="h-4 w-4 shrink-0 mt-0.5 text-graphite-900" />
        <span>
          Automated detection outputs are analytical aids intended to support expert review. This
          report is not a certified forensic conclusion or legal determination of authenticity.
        </span>
      </div>

      {/* Case Metadata + Model Metadata + Route Summary */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-3">
        <div className="surface-card p-5 space-y-3">
          <h3 className="card-heading">Case &amp; Media Metadata</h3>
          <dl className="divide-y divide-stone-200 text-[12.5px]">
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Analysis ID</dt>
              <dd className="font-mono text-graphite-900">{report.analysis_id}</dd>
            </div>
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Original Filename</dt>
              <dd className="font-mono text-graphite-900 truncate max-w-[175px]">{report.filename}</dd>
            </div>
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Media Type</dt>
              <dd className="font-mono uppercase text-graphite-900">{report.media_type}</dd>
            </div>
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Resolution / Size</dt>
              <dd className="font-mono text-graphite-900">
                {report.resolution} · {formatBytes(report.file_size_bytes)}
              </dd>
            </div>
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Quality Score</dt>
              <dd className="font-mono text-graphite-900">
                {q.composite_quality_score.toFixed(1)} / 100 ({q.quality_classification})
              </dd>
            </div>
          </dl>
        </div>

        <div className="surface-card p-5 space-y-3">
          <h3 className="card-heading">Model Metadata</h3>
          <dl className="divide-y divide-stone-200 text-[12.5px]">
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500 shrink-0">Primary Model</dt>
              <dd className="font-mono text-graphite-900 truncate" title={d.model_info.model_id}>
                {d.model_info.model_id}
              </dd>
            </div>
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Architecture</dt>
              <dd className="font-mono text-graphite-900 truncate">{d.model_info.architecture}</dd>
            </div>
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Compute Device</dt>
              <dd className="font-mono text-graphite-900">{d.model_info.device}</dd>
            </div>
            <div className="flex justify-between py-2 gap-2">
              <dt className="text-muted-500">Frames Evaluated</dt>
              <dd className="font-mono text-graphite-900">{d.frames_evaluated}</dd>
            </div>
            <div className="pt-2">
              <dt className="text-muted-500 mb-0.5">Aggregation</dt>
              <dd className="text-graphite-900 leading-snug">
                {d.aggregation_method ?? 'Not executed'}
              </dd>
            </div>
          </dl>
        </div>

        <div className="surface-card p-5 space-y-3">
          <h3 className="card-heading">Selected Adaptive Route</h3>
          <div className="font-mono text-[11.5px] font-medium text-copper-600">{a.route_id}</div>
          <p className="text-[13px] font-medium text-graphite-900">{a.route_name}</p>
          <ul className="divide-y divide-stone-200 border-t border-stone-200 pt-1 text-[12px]">
            {a.module_executions.map((m) => (
              <li key={m.module_id} className="flex items-center justify-between py-1.5 gap-2">
                <span className="truncate text-graphite-900">{m.module_name}</span>
                <span className="font-mono text-[10.5px] text-muted-500 shrink-0">{m.status}</span>
              </li>
            ))}
          </ul>
        </div>
      </section>

      {/* Multi-Model Evidence Fusion Breakdown */}
      {(fusion || individualModels.length > 0) && (
        <section className="surface-card overflow-hidden">
          <div className="flex flex-wrap items-center justify-between gap-2 border-b border-stone-200 px-6 py-4">
            <div>
              <h3 className="card-heading">Evidence Fusion &amp; Module-Level Model Outputs</h3>
              {fusion && <p className="mt-0.5 text-[12.5px] text-muted-600">{fusion.explanation}</p>}
            </div>
            {fusion && (
              <span className="rounded border border-stone-300 bg-ivory-100 px-2.5 py-1 font-mono text-[11px] text-graphite-900">
                Strategy: {fusion.strategy}
              </span>
            )}
          </div>

          {individualModels.length > 0 && (
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[12.5px]">
                <thead className="border-b border-stone-200 bg-ivory-100/70">
                  <tr>
                    <th className="table-header-cell pl-6">Model</th>
                    <th className="table-header-cell">Modality</th>
                    <th className="table-header-cell">Status</th>
                    <th className="table-header-cell">Raw Output</th>
                    <th className="table-header-cell">Calibrated Fake %</th>
                    <th className="table-header-cell">Weight</th>
                    <th className="table-header-cell pr-6">Notes</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-200">
                  {individualModels.map((im) => (
                    <tr key={im.model_key}>
                      <td className="px-4 py-3 pl-6">
                        <div className="font-mono text-[12px] text-graphite-900">{im.model_id}</div>
                        <div className="text-[11px] text-muted-500">{im.architecture}</div>
                      </td>
                      <td className="px-4 py-3 font-mono text-[11.5px] text-muted-600">{im.modality}</td>
                      <td className="px-4 py-3 font-mono text-[11.5px] text-muted-600">{im.status}</td>
                      <td className="px-4 py-3 font-mono text-[12px] text-graphite-900">
                        {im.prediction
                          ? `${im.prediction} (${((im.confidence ?? 0) * 100).toFixed(1)}%)`
                          : '—'}
                      </td>
                      <td className="px-4 py-3 font-mono text-[12px] text-graphite-900">
                        {im.calibrated_fake_probability !== null
                          ? `${(im.calibrated_fake_probability * 100).toFixed(1)}%`
                          : '—'}
                      </td>
                      <td className="px-4 py-3 font-mono text-[12px] text-graphite-900">
                        {im.reliability_weight.toFixed(2)}
                      </td>
                      <td className="px-4 py-3 pr-6 max-w-xs text-[12px] text-muted-600">{im.note}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}

          {fusion && (
            <div className="border-t border-stone-200 bg-ivory-100/50 px-6 py-3 text-[12px] text-muted-600">
              <strong className="font-semibold text-graphite-900">Calibration Policy:</strong>{' '}
              {fusion.calibration_note}
            </div>
          )}
        </section>
      )}

      {/* Video Frame-Level Probability Chart */}
      {report.media_type === 'video' && frameChartData.length > 1 && (
        <section className="surface-card p-6">
          <div className="mb-4">
            <h3 className="card-heading">Frame-Level Probability Distribution</h3>
            <p className="text-[12.5px] text-muted-500">
              Per-frame neural classification scores across uniformly sampled video timestamps
            </p>
          </div>
          <div className="h-60 w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={frameChartData} margin={{ top: 8, right: 16, left: -12, bottom: 5 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="#E6E3DA" vertical={false} />
                <XAxis dataKey="label" tick={{ fill: '#777D78', fontSize: 11 }} />
                <YAxis domain={[0, 100]} unit="%" tick={{ fill: '#777D78', fontSize: 11 }} />
                <Tooltip contentStyle={TOOLTIP_STYLE} />
                <Bar dataKey="deepfakePct" name="Deepfake %" fill="#A84646" radius={[3, 3, 0, 0]} />
                <Bar dataKey="realPct" name="Real %" fill="#3D7A5A" radius={[3, 3, 0, 0]} />
              </BarChart>
            </ResponsiveContainer>
          </div>
        </section>
      )}

      {/* 5-Question Structured Evidence Summary */}
      {xaiItems.length > 0 && (
        <section className="surface-card p-6 space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div>
              <h3 className="card-heading">Structured Forensic Evidence Summary</h3>
              <p className="text-[12.5px] text-muted-500">
                Each finding documents observation, source module, relevance, reliability, and limitations
              </p>
            </div>
            <button
              type="button"
              onClick={() => onNavigate('forensics')}
              className="btn-secondary text-[12.5px]"
            >
              Inspect Evidence Visuals
            </button>
          </div>

          <div className="grid grid-cols-1 gap-4 lg:grid-cols-2">
            {xaiItems.map((item) => (
              <div key={item.finding_id} className="surface-inset p-4 space-y-2 text-[12.5px]">
                <div className="flex items-start justify-between gap-2">
                  <h4 className="font-semibold text-graphite-900">{item.what_detected}</h4>
                  <span className="font-mono text-[11px] font-medium text-copper-700 shrink-0">
                    Rel: {(item.reliability_score * 100).toFixed(0)}%
                  </span>
                </div>
                <dl className="space-y-1.5 text-[12px]">
                  <div>
                    <dt className="inline font-medium text-muted-600">Module: </dt>
                    <dd className="inline font-mono text-graphite-900">{item.detecting_module}</dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-muted-600">Relevance: </dt>
                    <dd className="inline text-graphite-900">{item.why_suspicious}</dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-muted-600">Reliability: </dt>
                    <dd className="inline text-muted-600">{item.reliability_assessment}</dd>
                  </div>
                  <div>
                    <dt className="inline font-medium text-muted-600">Limitations: </dt>
                    <dd className="inline text-muted-500">{item.limitations}</dd>
                  </div>
                </dl>
              </div>
            ))}
          </div>
        </section>
      )}

      {/* Limitations */}
      <section className="surface-card p-6 space-y-3">
        <h3 className="card-heading">Analysis Limitations</h3>
        <ul className="list-disc space-y-1.5 pl-5 text-[13px] text-muted-600">
          {report.analysis_limitations.map((lim, i) => (
            <li key={i}>{lim}</li>
          ))}
        </ul>
      </section>
    </div>
  );
};
