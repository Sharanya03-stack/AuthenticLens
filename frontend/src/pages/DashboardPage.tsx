import React from 'react';
import {
  BarChart,
  Bar,
  XAxis,
  YAxis,
  CartesianGrid,
  Tooltip,
  ResponsiveContainer,
  PieChart,
  Pie,
  Cell,
} from 'recharts';
import {
  AlertCircle,
  ArrowRight,
  CheckCircle2,
  FileSearch,
  HelpCircle,
  ScanSearch,
  ShieldAlert,
} from 'lucide-react';
import type { DashboardStats, HealthResponse, HistoryItem } from '../types/api';
import { MetricCard } from '../components/MetricCard';
import { PredictionBadge, QualityBadge } from '../components/StatusBadge';
import { formatTimestamp } from '../api/client';
import type { NavPage } from '../components/Layout';

interface DashboardPageProps {
  stats: DashboardStats | null;
  history: HistoryItem[];
  health: HealthResponse | null;
  loading: boolean;
  onNavigate: (page: NavPage) => void;
  onSelectAnalysis: (analysisId: string) => void;
}

const QUALITY_COLORS: Record<string, string> = {
  'HIGH QUALITY': '#3D7A5A',
  'MEDIUM QUALITY': '#526A7E',
  'LOW QUALITY': '#B8794B',
};

const ROUTE_COLORS = ['#202321', '#B8794B', '#526A7E', '#777D78'];

const CHART_TOOLTIP_STYLE = {
  backgroundColor: '#FAF9F5',
  borderColor: '#D8D5CC',
  borderRadius: '6px',
  color: '#202321',
  fontSize: '12px',
  boxShadow: '0 2px 6px rgba(32, 35, 33, 0.08)',
};

export const DashboardPage: React.FC<DashboardPageProps> = ({
  stats,
  history,
  health,
  loading,
  onNavigate,
  onSelectAnalysis,
}) => {
  const total = stats?.total_analyzed ?? 0;
  const realCount = stats?.real_predictions ?? 0;
  const fakeCount = stats?.deepfake_predictions ?? 0;
  const inconclusiveCount = stats?.inconclusive_predictions ?? 0;

  const qualityChartData = [
    { name: 'HIGH', fullTier: 'HIGH QUALITY', count: stats?.quality_distribution?.['HIGH QUALITY'] ?? 0 },
    { name: 'MEDIUM', fullTier: 'MEDIUM QUALITY', count: stats?.quality_distribution?.['MEDIUM QUALITY'] ?? 0 },
    { name: 'LOW', fullTier: 'LOW QUALITY', count: stats?.quality_distribution?.['LOW QUALITY'] ?? 0 },
  ];

  const routeEntries = Object.entries(stats?.route_distribution ?? {}).map(([name, value]) => ({
    name: name.replace(' Pipeline', ''),
    value,
  }));

  return (
    <div className="space-y-7">
      {/* KPI Section */}
      <section aria-label="Key forensic metrics" className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <MetricCard
          title="Total Media Analyzed"
          value={loading ? '—' : total}
          subtitle={
            stats
              ? `${stats.media_type_distribution.image ?? 0} images · ${stats.media_type_distribution.video ?? 0} videos`
              : 'Live database total'
          }
          icon={FileSearch}
          tone="neutral"
        />
        <MetricCard
          title="Authentic Media Predictions"
          value={loading ? '—' : realCount}
          subtitle={
            total > 0 ? `${((realCount / total) * 100).toFixed(1)}% of analyzed files` : 'No completed predictions'
          }
          icon={CheckCircle2}
          tone="real"
        />
        <MetricCard
          title="Deepfake Predictions"
          value={loading ? '—' : fakeCount}
          subtitle={
            total > 0 ? `${((fakeCount / total) * 100).toFixed(1)}% flagged manipulated` : 'No completed predictions'
          }
          icon={ShieldAlert}
          tone="fake"
        />
        <MetricCard
          title="Inconclusive Results"
          value={loading ? '—' : inconclusiveCount}
          subtitle={
            total > 0
              ? `Avg processing ${(stats!.average_processing_time_ms / 1000).toFixed(2)}s`
              : 'Abstains on insufficient evidence'
          }
          icon={HelpCircle}
          tone="inconclusive"
        />
      </section>

      {/* Model Readiness Notice */}
      {health && health.model.status !== 'READY' && (
        <div className="flex items-start gap-3 rounded-lg border border-semantic-inconclusiveBorder bg-semantic-inconclusiveBg px-4 py-3.5 text-[13.5px] text-semantic-inconclusiveText">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <div>
            <p className="font-semibold">Primary Deepfake Detection Model Not Configured</p>
            <p className="mt-0.5 text-[13px] opacity-90">{health.model.message}</p>
          </div>
        </div>
      )}

      {/* Charts Row */}
      <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        <div className="surface-card p-6 lg:col-span-7">
          <div className="mb-5">
            <h2 className="card-heading">Media Quality Distribution</h2>
            <p className="mt-0.5 text-[12.5px] text-muted-500">
              Objective signal fidelity tiers recorded across analyzed media
            </p>
          </div>

          {total === 0 ? (
            <div className="flex h-60 flex-col items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100/60 p-6 text-center">
              <p className="text-[14px] font-medium text-graphite-900">No quality telemetry recorded yet</p>
              <p className="mt-1 max-w-sm text-[12.5px] text-muted-500">
                Upload an image or video in Media Analysis to populate live quality distribution metrics.
              </p>
              <button
                type="button"
                onClick={() => onNavigate('analyze')}
                className="btn-primary mt-4"
              >
                <ScanSearch className="h-4 w-4" />
                Start First Analysis
              </button>
            </div>
          ) : (
            <div className="h-64 w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={qualityChartData} margin={{ top: 8, right: 16, left: -14, bottom: 4 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="#E6E3DA" vertical={false} />
                  <XAxis
                    dataKey="name"
                    tick={{ fill: '#5C625D', fontSize: 12 }}
                    axisLine={{ stroke: '#D8D5CC' }}
                    tickLine={false}
                  />
                  <YAxis
                    allowDecimals={false}
                    tick={{ fill: '#777D78', fontSize: 11 }}
                    axisLine={false}
                    tickLine={false}
                  />
                  <Tooltip contentStyle={CHART_TOOLTIP_STYLE} cursor={{ fill: '#EAE7DD' }} />
                  <Bar dataKey="count" name="Media Count" radius={[4, 4, 0, 0]} maxBarSize={56}>
                    {qualityChartData.map((entry) => (
                      <Cell key={entry.fullTier} fill={QUALITY_COLORS[entry.fullTier] || '#202321'} />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          )}
        </div>

        <div className="surface-card p-6 lg:col-span-5">
          <div className="mb-5">
            <h2 className="card-heading">Adaptive Route Utilization</h2>
            <p className="mt-0.5 text-[12.5px] text-muted-500">
              Distribution of detection pipelines selected by the adaptive engine
            </p>
          </div>

          {routeEntries.length === 0 ? (
            <div className="flex h-60 flex-col items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100/60 p-6 text-center">
              <p className="text-[14px] font-medium text-graphite-900">Awaiting adaptive routing runs</p>
              <p className="mt-1 max-w-xs text-[12.5px] text-muted-500">
                HIGH, MEDIUM, and LOW quality media dynamically route to distinct forensic pipelines.
              </p>
            </div>
          ) : (
            <div className="space-y-4">
              <div className="h-44 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <PieChart>
                    <Pie
                      data={routeEntries}
                      dataKey="value"
                      nameKey="name"
                      cx="50%"
                      cy="50%"
                      innerRadius={46}
                      outerRadius={72}
                      paddingAngle={2}
                      stroke="#FAF9F5"
                      strokeWidth={2}
                    >
                      {routeEntries.map((entry, idx) => (
                        <Cell key={entry.name} fill={ROUTE_COLORS[idx % ROUTE_COLORS.length]} />
                      ))}
                    </Pie>
                    <Tooltip contentStyle={CHART_TOOLTIP_STYLE} />
                  </PieChart>
                </ResponsiveContainer>
              </div>
              <div className="divide-y divide-stone-200 border-t border-stone-200 pt-2">
                {routeEntries.map((r, idx) => (
                  <div key={r.name} className="flex items-center justify-between py-2 text-[12.5px]">
                    <span className="flex items-center gap-2.5 text-graphite-900 truncate">
                      <span
                        className="h-2.5 w-2.5 rounded-sm shrink-0"
                        style={{ backgroundColor: ROUTE_COLORS[idx % ROUTE_COLORS.length] }}
                      />
                      <span className="truncate">{r.name}</span>
                    </span>
                    <span className="font-mono text-[12px] font-semibold text-graphite-900 tabular-nums">
                      {r.value}
                    </span>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      </section>

      {/* Recent Analysis Activity */}
      <section className="surface-card overflow-hidden">
        <div className="flex items-center justify-between border-b border-stone-200 px-6 py-4">
          <div>
            <h2 className="card-heading">Recent Analysis Activity</h2>
            <p className="mt-0.5 text-[12.5px] text-muted-500">
              Latest forensic evaluations stored in the case database
            </p>
          </div>
          <button
            type="button"
            onClick={() => onNavigate('history')}
            className="inline-flex items-center gap-1 text-[13px] font-medium text-copper-600 hover:text-copper-700"
          >
            <span>View All History</span>
            <ArrowRight className="h-3.5 w-3.5" />
          </button>
        </div>

        {history.length === 0 ? (
          <div className="px-6 py-10 text-center text-[13.5px] text-muted-500">
            No media files have been analyzed yet. Submit a file in{' '}
            <button
              type="button"
              onClick={() => onNavigate('analyze')}
              className="font-medium text-copper-600 underline underline-offset-2 hover:text-copper-700"
            >
              Media Analysis
            </button>
            .
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[13.5px]">
              <thead className="border-b border-stone-200 bg-ivory-100/70">
                <tr>
                  <th className="table-header-cell pl-6">Filename</th>
                  <th className="table-header-cell">Type</th>
                  <th className="table-header-cell">Quality Tier</th>
                  <th className="table-header-cell">Adaptive Route</th>
                  <th className="table-header-cell">Prediction</th>
                  <th className="table-header-cell">Confidence</th>
                  <th className="table-header-cell">Timestamp</th>
                  <th className="table-header-cell pr-6 text-right">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-200">
                {history.slice(0, 6).map((item) => (
                  <tr
                    key={item.analysis_id}
                    className="transition-colors duration-150 hover:bg-ivory-100/70"
                  >
                    <td className="px-4 py-3.5 pl-6">
                      <div
                        className="max-w-[200px] truncate font-medium text-graphite-900"
                        title={item.filename}
                      >
                        {item.filename}
                      </div>
                      <div className="font-mono text-[11px] text-muted-500">{item.resolution}</div>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-[11.5px] uppercase text-muted-600">
                      {item.media_type}
                    </td>
                    <td className="px-4 py-3.5">
                      <QualityBadge tier={item.quality_classification} />
                    </td>
                    <td className="px-4 py-3.5 max-w-[210px] truncate text-[12.5px] text-muted-600">
                      {item.adaptive_route_name}
                    </td>
                    <td className="px-4 py-3.5">
                      <PredictionBadge prediction={item.prediction} />
                    </td>
                    <td className="px-4 py-3.5 font-mono text-[12px] text-graphite-900 tabular-nums">
                      {item.confidence !== null ? `${(item.confidence * 100).toFixed(1)}%` : 'N/A'}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-[11.5px] text-muted-500 whitespace-nowrap">
                      {formatTimestamp(item.created_at)}
                    </td>
                    <td className="px-4 py-3.5 pr-6 text-right">
                      <button
                        type="button"
                        onClick={() => onSelectAnalysis(item.analysis_id)}
                        className="btn-secondary py-1.5 px-3 text-[12.5px]"
                      >
                        Inspect
                      </button>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
