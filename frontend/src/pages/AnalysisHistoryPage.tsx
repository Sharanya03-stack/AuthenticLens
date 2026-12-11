import React, { useMemo, useState } from 'react';
import {
  Download,
  History,
  RefreshCw,
  ScanSearch,
  Search,
  Trash2,
} from 'lucide-react';
import type { HistoryItem } from '../types/api';
import { PredictionBadge, QualityBadge } from '../components/StatusBadge';
import { EmptyState } from '../components/EmptyState';
import { ConfirmModal } from '../components/ConfirmModal';
import { formatBytes, formatTimestamp, getDownloadReportUrl } from '../api/client';
import type { NavPage } from '../components/Layout';

interface AnalysisHistoryPageProps {
  items: HistoryItem[];
  loading: boolean;
  onRefresh: () => void;
  onSelectAnalysis: (analysisId: string) => void;
  onDeleteAnalysis: (analysisId: string) => void;
  onNavigate: (page: NavPage) => void;
}

const PAGE_SIZE = 15;

export const AnalysisHistoryPage: React.FC<AnalysisHistoryPageProps> = ({
  items,
  loading,
  onRefresh,
  onSelectAnalysis,
  onDeleteAnalysis,
  onNavigate,
}) => {
  const [query, setQuery] = useState('');
  const [verdictFilter, setVerdictFilter] = useState<string>('ALL');
  const [qualityFilter, setQualityFilter] = useState<string>('ALL');
  const [dateFilter, setDateFilter] = useState<string>('ALL');
  const [page, setPage] = useState<number>(1);
  const [pendingDelete, setPendingDelete] = useState<HistoryItem | null>(null);

  const filtered = useMemo(() => {
    const q = query.trim().toLowerCase();
    const now = Date.now();
    const dayMs = 24 * 60 * 60 * 1000;

    return items.filter((item) => {
      if (verdictFilter !== 'ALL' && item.prediction !== verdictFilter) return false;
      if (qualityFilter !== 'ALL' && item.quality_classification !== qualityFilter) return false;
      if (dateFilter !== 'ALL') {
        const ts = new Date(item.created_at).getTime();
        if (!Number.isNaN(ts)) {
          if (dateFilter === '24H' && now - ts > dayMs) return false;
          if (dateFilter === '7D' && now - ts > 7 * dayMs) return false;
          if (dateFilter === '30D' && now - ts > 30 * dayMs) return false;
        }
      }
      if (
        q &&
        !item.filename.toLowerCase().includes(q) &&
        !item.analysis_id.toLowerCase().includes(q) &&
        !item.adaptive_route_name.toLowerCase().includes(q)
      ) {
        return false;
      }
      return true;
    });
  }, [items, query, verdictFilter, qualityFilter, dateFilter]);

  const totalPages = Math.max(1, Math.ceil(filtered.length / PAGE_SIZE));
  const safePage = Math.min(page, totalPages);
  const visible = filtered.slice((safePage - 1) * PAGE_SIZE, safePage * PAGE_SIZE);

  return (
    <div className="space-y-6">
      {/* Search & Filters */}
      <section className="surface-card flex flex-col gap-3 p-4 lg:flex-row lg:items-center lg:justify-between">
        <div className="flex flex-1 flex-wrap items-center gap-2.5">
          <div className="relative flex-1 min-w-[220px]">
            <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-muted-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => {
                setQuery(e.target.value);
                setPage(1);
              }}
              placeholder="Search analysis ID, filename, or route..."
              className="field-input w-full pl-9"
            />
          </div>

          <select
            value={verdictFilter}
            onChange={(e) => {
              setVerdictFilter(e.target.value);
              setPage(1);
            }}
            className="field-input text-[12.5px]"
            aria-label="Filter by verdict"
          >
            <option value="ALL">All Verdicts</option>
            <option value="REAL">REAL</option>
            <option value="DEEPFAKE">DEEPFAKE</option>
            <option value="INCONCLUSIVE">INCONCLUSIVE</option>
            <option value="MODEL NOT CONFIGURED">MODEL NOT CONFIGURED</option>
          </select>

          <select
            value={qualityFilter}
            onChange={(e) => {
              setQualityFilter(e.target.value);
              setPage(1);
            }}
            className="field-input text-[12.5px]"
            aria-label="Filter by quality tier"
          >
            <option value="ALL">All Quality Tiers</option>
            <option value="HIGH QUALITY">HIGH QUALITY</option>
            <option value="MEDIUM QUALITY">MEDIUM QUALITY</option>
            <option value="LOW QUALITY">LOW QUALITY</option>
          </select>

          <select
            value={dateFilter}
            onChange={(e) => {
              setDateFilter(e.target.value);
              setPage(1);
            }}
            className="field-input text-[12.5px]"
            aria-label="Filter by date range"
          >
            <option value="ALL">All Dates</option>
            <option value="24H">Last 24 Hours</option>
            <option value="7D">Last 7 Days</option>
            <option value="30D">Last 30 Days</option>
          </select>
        </div>

        <button
          type="button"
          onClick={onRefresh}
          disabled={loading}
          className="btn-secondary shrink-0"
        >
          <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
          <span>Refresh</span>
        </button>
      </section>

      {/* Case Management Table */}
      {items.length === 0 ? (
        <EmptyState
          icon={History}
          title="No Previous Analyses"
          description="Completed image and video forensic evaluations are persisted in SQLite and listed here for inspection, export, or deletion."
          actions={
            <button type="button" onClick={() => onNavigate('analyze')} className="btn-primary">
              <ScanSearch className="h-4 w-4" />
              Analyze Media
            </button>
          }
        />
      ) : filtered.length === 0 ? (
        <div className="surface-card px-6 py-10 text-center text-[13.5px] text-muted-500">
          No analysis cases match the active search query or filters.
        </div>
      ) : (
        <section className="surface-card overflow-hidden">
          <div className="overflow-x-auto">
            <table className="w-full text-left text-[13px]">
              <thead className="border-b border-stone-200 bg-ivory-100/70">
                <tr>
                  <th className="table-header-cell pl-5">Analysis ID</th>
                  <th className="table-header-cell">Filename</th>
                  <th className="table-header-cell">Type</th>
                  <th className="table-header-cell">Verdict</th>
                  <th className="table-header-cell">Quality Tier</th>
                  <th className="table-header-cell">Adaptive Route</th>
                  <th className="table-header-cell">Timestamp</th>
                  <th className="table-header-cell pr-5 text-right">Actions</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-stone-200">
                {visible.map((item) => (
                  <tr
                    key={item.analysis_id}
                    className="transition-colors duration-150 hover:bg-ivory-100/70"
                  >
                    <td className="px-4 py-3.5 pl-5 font-mono text-[11.5px] text-muted-600">
                      {item.analysis_id}
                    </td>
                    <td className="px-4 py-3.5">
                      <div
                        className="max-w-[190px] truncate font-medium text-graphite-900"
                        title={item.filename}
                      >
                        {item.filename}
                      </div>
                      <div className="font-mono text-[11px] text-muted-500">
                        {item.resolution} · {formatBytes(item.file_size_bytes)}
                      </div>
                    </td>
                    <td className="px-4 py-3.5 font-mono text-[11.5px] uppercase text-muted-600">
                      {item.media_type}
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="space-y-1">
                        <PredictionBadge prediction={item.prediction} />
                        {item.confidence !== null && (
                          <div className="font-mono text-[11px] text-muted-500">
                            {(item.confidence * 100).toFixed(1)}%
                          </div>
                        )}
                      </div>
                    </td>
                    <td className="px-4 py-3.5">
                      <QualityBadge tier={item.quality_classification} />
                    </td>
                    <td className="px-4 py-3.5 max-w-[190px] truncate text-[12px] text-muted-600">
                      {item.adaptive_route_name}
                    </td>
                    <td className="px-4 py-3.5 font-mono text-[11.5px] text-muted-500 whitespace-nowrap">
                      {formatTimestamp(item.created_at)}
                    </td>
                    <td className="px-4 py-3.5 pr-5 text-right whitespace-nowrap">
                      <div className="inline-flex items-center gap-1.5">
                        <button
                          type="button"
                          onClick={() => onSelectAnalysis(item.analysis_id)}
                          className="btn-secondary py-1.5 px-2.5 text-[12px]"
                        >
                          Inspect
                        </button>
                        <a
                          href={getDownloadReportUrl(item.analysis_id, 'markdown')}
                          download
                          className="rounded-md border border-stone-300 bg-ivory-50 p-1.5 text-muted-600 transition-colors hover:bg-ivory-200 hover:text-graphite-900"
                          title="Download Markdown report"
                        >
                          <Download className="h-3.5 w-3.5" />
                        </a>
                        <button
                          type="button"
                          onClick={() => setPendingDelete(item)}
                          className="rounded-md border border-transparent p-1.5 text-muted-500 transition-colors hover:border-semantic-fakeBorder hover:bg-semantic-fakeBg hover:text-semantic-fakeText"
                          title="Delete record"
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                        </button>
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {totalPages > 1 && (
            <div className="flex items-center justify-between border-t border-stone-200 bg-ivory-100/50 px-5 py-3 text-[12.5px]">
              <span className="text-muted-500">
                Showing {(safePage - 1) * PAGE_SIZE + 1}–
                {Math.min(safePage * PAGE_SIZE, filtered.length)} of {filtered.length} cases
              </span>
              <div className="flex items-center gap-2">
                <button
                  type="button"
                  onClick={() => setPage((p) => Math.max(1, p - 1))}
                  disabled={safePage === 1}
                  className="btn-secondary py-1 px-2.5 text-[12px]"
                >
                  Previous
                </button>
                <span className="font-mono text-[12px] text-graphite-900">
                  {safePage} / {totalPages}
                </span>
                <button
                  type="button"
                  onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                  disabled={safePage === totalPages}
                  className="btn-secondary py-1 px-2.5 text-[12px]"
                >
                  Next
                </button>
              </div>
            </div>
          )}
        </section>
      )}

      <ConfirmModal
        open={pendingDelete !== null}
        title="Delete Analysis Record"
        description={
          pendingDelete
            ? `Permanently delete forensic report "${pendingDelete.filename}" (${pendingDelete.analysis_id}) from the database? This action cannot be undone.`
            : ''
        }
        confirmLabel="Delete Permanently"
        onCancel={() => setPendingDelete(null)}
        onConfirm={() => {
          if (pendingDelete) {
            onDeleteAnalysis(pendingDelete.analysis_id);
            setPendingDelete(null);
          }
        }}
      />
    </div>
  );
};
