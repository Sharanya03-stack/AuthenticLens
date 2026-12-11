import React from 'react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight, Gauge, Info, ScanSearch } from 'lucide-react';
import type { AnalysisReport } from '../types/api';
import { QualityBadge } from '../components/StatusBadge';
import { EmptyState } from '../components/EmptyState';
import { formatBytes } from '../api/client';
import type { NavPage } from '../components/Layout';

interface QualityAssessmentPageProps {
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

export const QualityAssessmentPage: React.FC<QualityAssessmentPageProps> = ({
  report,
  onNavigate,
}) => {
  if (!report) {
    return (
      <EmptyState
        icon={Gauge}
        title="No Active Quality Assessment"
        description="Analyze a media file or select a past case from Analysis History to inspect measured spatial resolution, sharpness, blur score, compression blockiness, and temporal indicators."
        actions={
          <>
            <button type="button" onClick={() => onNavigate('analyze')} className="btn-primary">
              <ScanSearch className="h-4 w-4" />
              Analyze Media
            </button>
            <button type="button" onClick={() => onNavigate('history')} className="btn-secondary">
              Open History
            </button>
          </>
        }
      />
    );
  }

  const q = report.quality_assessment;
  const c = q.compression_indicators;
  const t = q.temporal_indicators;
  const radial = report.forensic_artifacts?.radial_frequency_profile ?? [];

  const mainMeasurements = [
    { label: 'Spatial Resolution', value: `${q.resolution_width} × ${q.resolution_height}`, sub: `${q.resolution_label} (${q.megapixels} MP)` },
    { label: 'Sharpness (Laplacian Var)', value: q.laplacian_variance.toFixed(2), sub: q.blur_level },
    { label: 'Blur Score', value: `${q.blur_score.toFixed(1)} / 100`, sub: '0 = crisp · 100 = blurred' },
    { label: 'Compression Blockiness', value: c.blockiness_score.toFixed(4), sub: `Severity: ${c.compression_severity}` },
    { label: 'High-Frequency Noise (σ)', value: c.noise_level.toFixed(3), sub: 'Immerkaer 3×3 residual' },
    { label: 'Bits Per Pixel (BPP)', value: c.bits_per_pixel !== null ? String(c.bits_per_pixel) : 'N/A', sub: formatBytes(q.file_size_bytes) },
    { label: 'Luminance (Mean)', value: String(c.brightness_mean), sub: '0–255 grayscale range' },
    { label: 'Contrast (Std Dev)', value: String(c.contrast_std), sub: 'Global tonal dispersion' },
    { label: 'Dynamic Range', value: `${c.dynamic_range_score.toFixed(1)} / 100`, sub: '5th–95th percentile span' },
  ];

  return (
    <div className="space-y-6">
      {/* Structured Two-Column Layout */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* LEFT COLUMN: Summary + Main Measurements + Video Temporal Metrics */}
        <div className="space-y-6 lg:col-span-7">
          <div className="surface-card p-6 space-y-4">
            <div className="flex flex-wrap items-start justify-between gap-4">
              <div className="space-y-1.5 min-w-0">
                <div className="flex flex-wrap items-center gap-2.5">
                  <h2 className="section-heading truncate">{report.filename}</h2>
                  <QualityBadge tier={q.quality_classification} />
                </div>
                <p className="text-[13.5px] text-muted-600 leading-relaxed">
                  {q.classification_rationale}
                </p>
              </div>
              <div className="surface-inset px-4 py-3 text-right shrink-0">
                <div className="text-[11px] font-medium uppercase tracking-wider text-muted-500">
                  Composite Score
                </div>
                <div className="font-mono text-[24px] font-semibold text-graphite-900 tabular-nums">
                  {q.composite_quality_score.toFixed(1)}
                  <span className="text-[12px] font-normal text-muted-500"> / 100</span>
                </div>
              </div>
            </div>

            {/* Informational Note: Quality != Authenticity */}
            <div className="flex items-start gap-2.5 rounded-md border border-semantic-infoBorder bg-semantic-infoBg px-3.5 py-3 text-[12.5px] text-semantic-infoText">
              <Info className="h-4 w-4 shrink-0 mt-0.5" />
              <span>{q.authenticity_disclaimer}</span>
            </div>
          </div>

          <div className="surface-card p-6">
            <h3 className="card-heading mb-4">Spatial &amp; Compression Measurements</h3>
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              {mainMeasurements.map((m) => (
                <div key={m.label} className="surface-inset p-3.5">
                  <div className="text-[11.5px] font-medium text-muted-500">{m.label}</div>
                  <div className="mt-1 font-mono text-[15px] font-semibold text-graphite-900">
                    {m.value}
                  </div>
                  <div className="mt-0.5 text-[11px] text-muted-500 truncate" title={m.sub}>
                    {m.sub}
                  </div>
                </div>
              ))}
            </div>
          </div>

          {t && (
            <div className="surface-card p-6">
              <h3 className="card-heading mb-4">Video Temporal Quality Indicators</h3>
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                <div className="surface-inset p-3.5">
                  <div className="text-[11.5px] text-muted-500">Temporal Consistency</div>
                  <div className="mt-1 font-mono text-[15px] font-semibold text-graphite-900">
                    {t.temporal_consistency_score.toFixed(1)} / 100
                  </div>
                </div>
                <div className="surface-inset p-3.5">
                  <div className="text-[11.5px] text-muted-500">Motion Magnitude</div>
                  <div className="mt-1 font-mono text-[15px] font-semibold text-graphite-900">
                    {t.mean_motion_magnitude.toFixed(2)}
                  </div>
                </div>
                <div className="surface-inset p-3.5">
                  <div className="text-[11.5px] text-muted-500">Exposure Stability</div>
                  <div className="mt-1 font-mono text-[15px] font-semibold text-graphite-900">
                    {t.exposure_stability_score.toFixed(1)} / 100
                  </div>
                </div>
                <div className="surface-inset p-3.5">
                  <div className="text-[11.5px] text-muted-500">Audio Availability</div>
                  <div className="mt-1 font-mono text-[15px] font-semibold text-graphite-900">
                    {t.has_audio_track ? 'Detected' : 'Not Detected'}
                  </div>
                </div>
                <div className="surface-inset p-3.5">
                  <div className="text-[11.5px] text-muted-500">Sampled Frames</div>
                  <div className="mt-1 font-mono text-[15px] font-semibold text-graphite-900">
                    {t.sampled_frames}
                  </div>
                </div>
                <div className="surface-inset p-3.5">
                  <div className="text-[11.5px] text-muted-500">Duration / FPS</div>
                  <div className="mt-1 font-mono text-[15px] font-semibold text-graphite-900">
                    {t.duration_seconds}s · {t.fps} fps
                  </div>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* RIGHT COLUMN: Supporting Chart + Tier Interpretation + Thresholds */}
        <div className="space-y-6 lg:col-span-5">
          <div className="surface-card p-6">
            <div className="mb-4 flex items-center justify-between gap-2">
              <div>
                <h3 className="card-heading">Radial Frequency Profile</h3>
                <p className="text-[12px] text-muted-500">
                  2D FFT log-magnitude roll-off across spatial frequencies
                </p>
              </div>
              <button
                type="button"
                onClick={() => onNavigate('forensics')}
                className="btn-secondary py-1.5 px-2.5 text-[12px]"
              >
                Spectrum Map
              </button>
            </div>
            {radial.length > 0 ? (
              <div className="h-52 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={radial} margin={{ top: 6, right: 12, left: -16, bottom: 2 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E6E3DA" />
                    <XAxis dataKey="band" tick={{ fill: '#777D78', fontSize: 11 }} />
                    <YAxis tick={{ fill: '#777D78', fontSize: 11 }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Line
                      type="monotone"
                      dataKey="mean_log_magnitude"
                      name="Log Magnitude"
                      stroke="#B8794B"
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="rounded-md border border-dashed border-stone-300 bg-ivory-100/60 px-4 py-8 text-center text-[12.5px] text-muted-500">
                Frequency spectrum was bypassed for this media quality tier due to severe blur or
                compression masking high-frequency artifacts.
              </div>
            )}
          </div>

          <div className="surface-card p-6 space-y-4">
            <h3 className="card-heading">Quality Tier Interpretation</h3>
            <div className="space-y-3 text-[12.5px]">
              <div className="border-l-2 border-semantic-realText pl-3">
                <div className="font-semibold text-graphite-900">HIGH QUALITY</div>
                <p className="text-muted-600">
                  High spatial resolution, crisp focus, and minimal macroblocking. Fine pixel textures
                  and frequency spectra remain reliable for visual and FFT analysis.
                </p>
              </div>
              <div className="border-l-2 border-semantic-infoText pl-3">
                <div className="font-semibold text-graphite-900">MEDIUM QUALITY</div>
                <p className="text-muted-600">
                  Moderate downscaling, mild blur, or social-media compression. Visual analysis is
                  calibrated alongside consistency checks and blockiness-gated FFT.
                </p>
              </div>
              <div className="border-l-2 border-copper-500 pl-3">
                <div className="font-semibold text-graphite-900">LOW QUALITY</div>
                <p className="text-muted-600">
                  Heavy blur, low resolution, or strong compression. High-frequency cues are degraded;
                  routing prioritizes temporal motion, behavioral tracking, and audio where available.
                </p>
              </div>
            </div>
          </div>

          <div className="surface-card p-6">
            <h3 className="card-heading mb-3">Active Classification Thresholds</h3>
            <dl className="divide-y divide-stone-200 text-[12.5px]">
              <div className="flex justify-between py-2">
                <dt className="text-muted-500">HIGH Min Composite Score</dt>
                <dd className="font-mono text-graphite-900">≥ {q.thresholds_used.high_quality_min_score}</dd>
              </div>
              <div className="flex justify-between py-2">
                <dt className="text-muted-500">HIGH Min Laplacian Var</dt>
                <dd className="font-mono text-graphite-900">≥ {q.thresholds_used.high_min_laplacian_var}</dd>
              </div>
              <div className="flex justify-between py-2">
                <dt className="text-muted-500">MEDIUM Min Composite Score</dt>
                <dd className="font-mono text-graphite-900">≥ {q.thresholds_used.medium_quality_min_score}</dd>
              </div>
              <div className="flex justify-between py-2">
                <dt className="text-muted-500">MEDIUM Min Laplacian Var</dt>
                <dd className="font-mono text-graphite-900">≥ {q.thresholds_used.medium_min_laplacian_var}</dd>
              </div>
              <div className="flex justify-between py-2">
                <dt className="text-muted-500">FFT Blockiness Cutoff</dt>
                <dd className="font-mono text-graphite-900">≤ {q.thresholds_used.frequency_analysis_max_blockiness}</dd>
              </div>
            </dl>
          </div>
        </div>
      </div>

      <div className="flex justify-end">
        <button type="button" onClick={() => onNavigate('adaptive')} className="btn-primary">
          <span>Inspect Adaptive Routing Decision</span>
          <ArrowRight className="h-4 w-4" />
        </button>
      </div>
    </div>
  );
};
