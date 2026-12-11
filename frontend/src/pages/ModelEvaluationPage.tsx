import React, { useCallback, useEffect, useState } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import {
  AlertCircle,
  ChartNoAxesCombined,
  Download,
  ExternalLink,
  FileJson,
  FileText,
  Loader2,
  Play,
  RefreshCw,
} from 'lucide-react';
import {
  fetchDatasets,
  fetchEvaluationRuns,
  formatTimestamp,
  getDownloadEvaluationUrl,
  triggerEvaluationRun,
} from '../api/client';
import type {
  DatasetCatalogEntry,
  EvaluationRunReport,
  FusionStrategy,
} from '../types/api';
import { EmptyState } from '../components/EmptyState';

const ALL_CONDITIONS: {
  id: 'original' | 'medium_resolution' | 'low_resolution' | 'heavy_compression' | 'gaussian_noise';
  label: string;
}[] = [
  { id: 'original', label: 'Original' },
  { id: 'medium_resolution', label: 'Medium Res (480p)' },
  { id: 'low_resolution', label: 'Low Res (240p)' },
  { id: 'heavy_compression', label: 'Heavy JPEG (Q22)' },
  { id: 'gaussian_noise', label: 'Gaussian Noise' },
];

const TOOLTIP_STYLE = {
  backgroundColor: '#FAF9F5',
  borderColor: '#D8D5CC',
  borderRadius: '6px',
  color: '#202321',
  fontSize: '12px',
};

export const ModelEvaluationPage: React.FC = () => {
  const [datasets, setDatasets] = useState<DatasetCatalogEntry[]>([]);
  const [runs, setRuns] = useState<EvaluationRunReport[]>([]);
  const [selectedRunId, setSelectedRunId] = useState<string>('');
  const [selectedCondIdx, setSelectedCondIdx] = useState<number>(0);
  const [loading, setLoading] = useState<boolean>(true);
  const [running, setRunning] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const [datasetId, setDatasetId] = useState<string>('local_benchmark');
  const [split, setSplit] = useState<'test' | 'val' | 'train' | 'all'>('test');
  const [maxSamples, setMaxSamples] = useState<number>(20);
  const [fusionStrategy, setFusionStrategy] = useState<FusionStrategy>('quality_weighted');
  const [conditions, setConditions] = useState<
    ('original' | 'medium_resolution' | 'low_resolution' | 'heavy_compression' | 'gaussian_noise')[]
  >(['original', 'low_resolution', 'heavy_compression']);

  const loadData = useCallback(async () => {
    setLoading(true);
    try {
      const [ds, rList] = await Promise.all([fetchDatasets(), fetchEvaluationRuns()]);
      setDatasets(ds);
      setRuns(rList);
      const installed = ds.find((d) => d.local_status === 'AVAILABLE_LOCALLY');
      if (installed) setDatasetId(installed.dataset_id);
      if (rList.length > 0 && !selectedRunId) {
        setSelectedRunId(rList[0].run_id);
      }
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Failed to load evaluation data.');
    } finally {
      setLoading(false);
    }
  }, [selectedRunId]);

  useEffect(() => {
    void loadData();
  }, [loadData]);

  const toggleCondition = (
    id: 'original' | 'medium_resolution' | 'low_resolution' | 'heavy_compression' | 'gaussian_noise'
  ) => {
    setConditions((prev) =>
      prev.includes(id) ? (prev.length > 1 ? prev.filter((c) => c !== id) : prev) : [...prev, id]
    );
  };

  const handleRunEvaluation = async () => {
    setRunning(true);
    setError(null);
    try {
      const newRun = await triggerEvaluationRun({
        dataset_id: datasetId,
        split,
        max_samples: maxSamples,
        conditions,
        fusion_strategy: fusionStrategy,
      });
      setRuns((prev) => [newRun, ...prev]);
      setSelectedRunId(newRun.run_id);
      setSelectedCondIdx(0);
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Evaluation run failed.');
    } finally {
      setRunning(false);
    }
  };

  const activeRun = runs.find((r) => r.run_id === selectedRunId) ?? runs[0] ?? null;
  const activeCond = activeRun?.conditions[selectedCondIdx] ?? activeRun?.conditions[0] ?? null;
  const evaluatedDatasetIds = new Set(runs.map((r) => r.dataset_id));

  const fmtPct = (v: number | null) => (v !== null ? `${(v * 100).toFixed(1)}%` : 'N/A');

  const rocChartData = activeCond
    ? [
        ...activeCond.fixed_strategy.roc_curve.map((p) => ({
          fpr: p.fpr,
          fixed_tpr: p.tpr,
        })),
        ...activeCond.adaptive_strategy.roc_curve.map((p) => ({
          fpr: p.fpr,
          adaptive_tpr: p.tpr,
        })),
      ].sort((a, b) => a.fpr - b.fpr)
    : [];

  return (
    <div className="space-y-6">
      {error && (
        <div className="flex items-start gap-2.5 rounded-md border border-semantic-fakeBorder bg-semantic-fakeBg px-4 py-3 text-[13px] text-semantic-fakeText">
          <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
          <span>{error}</span>
        </div>
      )}

      {/* Dataset Registry */}
      <section className="surface-card overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-stone-200 px-6 py-4">
          <div>
            <h2 className="card-heading">Dataset Registry</h2>
            <p className="mt-0.5 text-[12.5px] text-muted-500">
              Official benchmark provenance, licensing terms, leakage policies, and local availability.
              Authorized datasets are placed under{' '}
              <code className="font-mono text-[11.5px] text-graphite-900">
                datasets/&lt;dataset_id&gt;/
              </code>
              .
            </p>
          </div>
          <button
            type="button"
            onClick={() => void loadData()}
            disabled={loading}
            className="btn-secondary"
          >
            <RefreshCw className={`h-3.5 w-3.5 ${loading ? 'animate-spin' : ''}`} />
            <span>Refresh</span>
          </button>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-[12.5px]">
            <thead className="border-b border-stone-200 bg-ivory-100/70">
              <tr>
                <th className="table-header-cell pl-6">Dataset Name</th>
                <th className="table-header-cell">License &amp; Provenance</th>
                <th className="table-header-cell">Leakage Prevention</th>
                <th className="table-header-cell">Availability</th>
                <th className="table-header-cell">Evaluation Status</th>
                <th className="table-header-cell pr-6 text-right">Reference</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-stone-200">
              {datasets.map((ds) => {
                const hasRun = evaluatedDatasetIds.has(ds.dataset_id);
                return (
                  <tr key={ds.dataset_id} className="hover:bg-ivory-100/60">
                    <td className="px-4 py-3.5 pl-6">
                      <div className="font-semibold text-graphite-900">{ds.name}</div>
                      <div className="font-mono text-[11px] text-muted-500">{ds.dataset_id}</div>
                    </td>
                    <td className="px-4 py-3.5 max-w-xs">
                      <span className="inline-block rounded border border-stone-300 bg-ivory-100 px-1.5 py-0.5 font-mono text-[10px] text-graphite-900 mb-1">
                        {ds.access_type}
                      </span>
                      <p className="text-[11.5px] text-muted-600 leading-snug">
                        {ds.license_and_terms}
                      </p>
                    </td>
                    <td className="px-4 py-3.5 max-w-xs text-[11.5px] text-muted-600">
                      {ds.leakage_prevention_policy}
                    </td>
                    <td className="px-4 py-3.5 whitespace-nowrap">
                      {ds.local_status === 'AVAILABLE_LOCALLY' ? (
                        <div>
                          <span className="rounded border border-semantic-realBorder bg-semantic-realBg px-2 py-0.5 font-mono text-[10.5px] font-medium text-semantic-realText">
                            INSTALLED ({ds.local_sample_count})
                          </span>
                          <div className="mt-1 font-mono text-[10.5px] text-muted-500">
                            splits: {ds.splits_available.join(', ')}
                          </div>
                        </div>
                      ) : (
                        <span className="rounded border border-stone-300 bg-ivory-200 px-2 py-0.5 font-mono text-[10.5px] text-muted-600">
                          NOT INSTALLED
                        </span>
                      )}
                    </td>
                    <td className="px-4 py-3.5 whitespace-nowrap font-mono text-[11px]">
                      {hasRun ? (
                        <span className="text-semantic-realText font-medium">Evaluated</span>
                      ) : (
                        <span className="text-muted-500">Not Evaluated</span>
                      )}
                    </td>
                    <td className="px-4 py-3.5 pr-6 text-right">
                      {ds.official_url.startsWith('http') ? (
                        <a
                          href={ds.official_url}
                          target="_blank"
                          rel="noreferrer"
                          className="inline-flex items-center gap-1 font-medium text-copper-600 hover:text-copper-700"
                        >
                          <span>Source</span>
                          <ExternalLink className="h-3 w-3" />
                        </a>
                      ) : (
                        <span className="font-mono text-[11px] text-muted-500">Local</span>
                      )}
                    </td>
                  </tr>
                );
              })}
            </tbody>
          </table>
        </div>
      </section>

      {/* Benchmark Execution Controls */}
      <section className="surface-card p-6 space-y-4">
        <div>
          <h2 className="card-heading">Run Comparative Benchmark (Fixed vs Quality-Aware Adaptive)</h2>
          <p className="mt-0.5 text-[12.5px] text-muted-500">
            Executes genuine inference across controlled degradation conditions using scikit-learn
            and psutil memory profiling.
          </p>
        </div>

        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4 text-[12.5px]">
          <div>
            <label htmlFor="eval-dataset" className="block font-medium text-graphite-900 mb-1">
              Dataset
            </label>
            <select
              id="eval-dataset"
              value={datasetId}
              onChange={(e) => setDatasetId(e.target.value)}
              className="field-input w-full text-[13px]"
            >
              {datasets.map((ds) => (
                <option key={ds.dataset_id} value={ds.dataset_id}>
                  {ds.name} ({ds.local_status === 'AVAILABLE_LOCALLY' ? `${ds.local_sample_count} files` : 'Not installed'})
                </option>
              ))}
            </select>
          </div>
          <div>
            <label htmlFor="eval-split" className="block font-medium text-graphite-900 mb-1">
              Split
            </label>
            <select
              id="eval-split"
              value={split}
              onChange={(e) => setSplit(e.target.value as 'test' | 'val' | 'train' | 'all')}
              className="field-input w-full text-[13px]"
            >
              <option value="test">test (held-out)</option>
              <option value="val">val</option>
              <option value="all">all</option>
            </select>
          </div>
          <div>
            <label htmlFor="eval-fusion" className="block font-medium text-graphite-900 mb-1">
              Fusion Strategy
            </label>
            <select
              id="eval-fusion"
              value={fusionStrategy}
              onChange={(e) => setFusionStrategy(e.target.value as FusionStrategy)}
              className="field-input w-full text-[13px]"
            >
              <option value="quality_weighted">quality_weighted</option>
              <option value="reliability_calibrated">reliability_calibrated</option>
              <option value="conservative_consensus">conservative_consensus</option>
            </select>
          </div>
          <div>
            <label htmlFor="eval-samples" className="block font-medium text-graphite-900 mb-1">
              Max Samples
            </label>
            <input
              id="eval-samples"
              type="number"
              min={2}
              max={200}
              value={maxSamples}
              onChange={(e) => setMaxSamples(Number(e.target.value))}
              className="field-input w-full font-mono text-[13px]"
            />
          </div>
        </div>

        <div className="flex flex-wrap items-center justify-between gap-3 pt-1">
          <div className="flex flex-wrap gap-2">
            {ALL_CONDITIONS.map((c) => {
              const active = conditions.includes(c.id);
              return (
                <button
                  key={c.id}
                  type="button"
                  onClick={() => toggleCondition(c.id)}
                  className={`rounded-md border px-2.5 py-1 text-[12px] font-medium transition-colors ${
                    active
                      ? 'border-copper-500 bg-copper-50 text-copper-700'
                      : 'border-stone-300 bg-ivory-50 text-muted-600 hover:bg-ivory-200'
                  }`}
                >
                  {c.label}
                </button>
              );
            })}
          </div>

          <button
            type="button"
            onClick={() => void handleRunEvaluation()}
            disabled={running}
            className="btn-accent"
          >
            {running ? (
              <>
                <Loader2 className="h-4 w-4 animate-spin" />
                <span>Running Benchmark...</span>
              </>
            ) : (
              <>
                <Play className="h-4 w-4" />
                <span>Run Benchmark</span>
              </>
            )}
          </button>
        </div>
      </section>

      {/* Evaluation Results — Strictly Real Computed Runs */}
      {!activeRun ? (
        <EmptyState
          icon={ChartNoAxesCombined}
          title="No evaluation results available. Run a benchmark to populate this section."
          description="AuthenticLens never fabricates model accuracy, confusion matrices, or ROC curves. Place an authorized labeled dataset under datasets/local_benchmark/ and execute a benchmark above."
        />
      ) : (
        <div className="space-y-6">
          {/* Run Selector & Export */}
          <div className="surface-card flex flex-wrap items-center justify-between gap-3 p-4">
            <div className="flex flex-wrap items-center gap-3">
              <select
                value={activeRun.run_id}
                onChange={(e) => {
                  setSelectedRunId(e.target.value);
                  setSelectedCondIdx(0);
                }}
                className="field-input text-[12.5px]"
                aria-label="Select stored evaluation run"
              >
                {runs.map((r) => (
                  <option key={r.run_id} value={r.run_id}>
                    {r.dataset_name} · {r.run_id} · {formatTimestamp(r.created_at)}
                  </option>
                ))}
              </select>
              <span className="font-mono text-[11.5px] text-muted-500">
                {activeRun.total_base_samples} samples · fusion={activeRun.fusion_strategy}
              </span>
            </div>
            <div className="flex items-center gap-2">
              <a
                href={getDownloadEvaluationUrl(activeRun.run_id, 'json')}
                download
                className="btn-secondary py-1.5 text-[12.5px]"
              >
                <FileJson className="h-3.5 w-3.5" />
                <span>JSON</span>
                <Download className="h-3 w-3" />
              </a>
              <a
                href={getDownloadEvaluationUrl(activeRun.run_id, 'markdown')}
                download
                className="btn-primary py-1.5 text-[12.5px]"
              >
                <FileText className="h-3.5 w-3.5" />
                <span>Markdown</span>
                <Download className="h-3 w-3" />
              </a>
            </div>
          </div>

          {/* Fixed vs Adaptive Metrics Table */}
          <section className="surface-card overflow-hidden">
            <div className="border-b border-stone-200 px-6 py-4">
              <h3 className="card-heading">Fixed vs Quality-Aware Adaptive Performance Comparison</h3>
            </div>
            <div className="overflow-x-auto">
              <table className="w-full text-left text-[12.5px]">
                <thead className="border-b border-stone-200 bg-ivory-100/70">
                  <tr>
                    <th className="table-header-cell pl-5">Condition</th>
                    <th className="table-header-cell">Strategy</th>
                    <th className="table-header-cell">Conclusive</th>
                    <th className="table-header-cell">Accuracy</th>
                    <th className="table-header-cell">Precision</th>
                    <th className="table-header-cell">Recall</th>
                    <th className="table-header-cell">F1</th>
                    <th className="table-header-cell">ROC-AUC</th>
                    <th className="table-header-cell">FPR / FNR</th>
                    <th className="table-header-cell pr-5">Latency / Mem</th>
                  </tr>
                </thead>
                <tbody className="divide-y divide-stone-200 font-mono text-[12px]">
                  {activeRun.conditions.map((cond, cIdx) => (
                    <React.Fragment key={cond.condition}>
                      {[cond.fixed_strategy, cond.adaptive_strategy].map((s, sIdx) => (
                        <tr
                          key={`${cond.condition}-${sIdx}`}
                          onClick={() => setSelectedCondIdx(cIdx)}
                          className={`cursor-pointer transition-colors ${
                            cIdx === selectedCondIdx
                              ? 'bg-copper-50/60'
                              : 'hover:bg-ivory-100/70'
                          }`}
                        >
                          <td className="px-4 py-3 pl-5 font-sans font-medium text-graphite-900">
                            {sIdx === 0 ? cond.condition : ''}
                          </td>
                          <td className="px-4 py-3 font-sans">
                            <span
                              className={
                                sIdx === 1
                                  ? 'font-semibold text-copper-700'
                                  : 'text-muted-600'
                              }
                            >
                              {s.strategy_name}
                            </span>
                          </td>
                          <td className="px-4 py-3 text-graphite-900">
                            {s.conclusive_samples}/{s.samples_evaluated}
                            {s.inconclusive_samples > 0 && (
                              <span className="ml-1 text-semantic-inconclusiveText">
                                ({s.inconclusive_samples} inc)
                              </span>
                            )}
                          </td>
                          <td className="px-4 py-3 font-semibold text-graphite-900">
                            {fmtPct(s.accuracy)}
                          </td>
                          <td className="px-4 py-3 text-graphite-900">{fmtPct(s.precision)}</td>
                          <td className="px-4 py-3 text-graphite-900">{fmtPct(s.recall)}</td>
                          <td className="px-4 py-3 text-graphite-900">{fmtPct(s.f1_score)}</td>
                          <td className="px-4 py-3 text-semantic-realText font-semibold">
                            {fmtPct(s.roc_auc)}
                          </td>
                          <td className="px-4 py-3 text-muted-600">
                            {fmtPct(s.fpr)} / {fmtPct(s.fnr)}
                          </td>
                          <td className="px-4 py-3 pr-5 text-muted-600">
                            {s.avg_inference_ms.toFixed(0)}ms · {s.peak_memory_mb.toFixed(0)}MB
                          </td>
                        </tr>
                      ))}
                    </React.Fragment>
                  ))}
                </tbody>
              </table>
            </div>
          </section>

          {/* Confusion Matrices + ROC Curve */}
          {activeCond && (
            <section className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="surface-card p-6 lg:col-span-6 space-y-4">
                <h3 className="card-heading">
                  Confusion Matrices —{' '}
                  <span className="font-mono text-[13px] text-copper-700">{activeCond.condition}</span>
                </h3>
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                  {[activeCond.fixed_strategy, activeCond.adaptive_strategy].map((s) => (
                    <div key={s.strategy_name} className="surface-inset p-4 space-y-2.5">
                      <div
                        className="truncate text-[12px] font-semibold text-graphite-900"
                        title={s.strategy_name}
                      >
                        {s.strategy_name}
                      </div>
                      <div className="grid grid-cols-2 gap-2 text-center font-mono">
                        <div className="rounded border border-semantic-realBorder bg-semantic-realBg p-2.5">
                          <div className="text-[10px] text-semantic-realText">TN</div>
                          <div className="text-[18px] font-semibold text-graphite-900">
                            {s.confusion_matrix.tn}
                          </div>
                        </div>
                        <div className="rounded border border-semantic-fakeBorder bg-semantic-fakeBg p-2.5">
                          <div className="text-[10px] text-semantic-fakeText">FP</div>
                          <div className="text-[18px] font-semibold text-graphite-900">
                            {s.confusion_matrix.fp}
                          </div>
                        </div>
                        <div className="rounded border border-semantic-inconclusiveBorder bg-semantic-inconclusiveBg p-2.5">
                          <div className="text-[10px] text-semantic-inconclusiveText">FN</div>
                          <div className="text-[18px] font-semibold text-graphite-900">
                            {s.confusion_matrix.fn}
                          </div>
                        </div>
                        <div className="rounded border border-semantic-infoBorder bg-semantic-infoBg p-2.5">
                          <div className="text-[10px] text-semantic-infoText">TP</div>
                          <div className="text-[18px] font-semibold text-graphite-900">
                            {s.confusion_matrix.tp}
                          </div>
                        </div>
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              <div className="surface-card p-6 lg:col-span-6 space-y-3">
                <h3 className="card-heading">
                  ROC Curves —{' '}
                  <span className="font-mono text-[13px] text-copper-700">{activeCond.condition}</span>
                </h3>
                {rocChartData.length > 0 ? (
                  <div className="h-60 w-full">
                    <ResponsiveContainer width="100%" height="100%">
                      <LineChart data={rocChartData} margin={{ top: 8, right: 16, left: -12, bottom: 5 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="#E6E3DA" />
                        <XAxis
                          dataKey="fpr"
                          type="number"
                          domain={[0, 1]}
                          tick={{ fill: '#777D78', fontSize: 11 }}
                        />
                        <YAxis domain={[0, 1]} tick={{ fill: '#777D78', fontSize: 11 }} />
                        <Tooltip contentStyle={TOOLTIP_STYLE} />
                        <Legend wrapperStyle={{ fontSize: '12px' }} />
                        <Line
                          type="monotone"
                          dataKey="fixed_tpr"
                          name="Fixed Strategy TPR"
                          stroke="#526A7E"
                          strokeWidth={2}
                          connectNulls
                        />
                        <Line
                          type="monotone"
                          dataKey="adaptive_tpr"
                          name="Adaptive Strategy TPR"
                          stroke="#B8794B"
                          strokeWidth={2.5}
                          connectNulls
                        />
                      </LineChart>
                    </ResponsiveContainer>
                  </div>
                ) : (
                  <div className="flex h-56 items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100/60 px-6 text-center text-[12.5px] text-muted-500">
                    ROC curves require both REAL and DEEPFAKE labeled samples in the evaluated split.
                  </div>
                )}
              </div>
            </section>
          )}
        </div>
      )}
    </div>
  );
};
