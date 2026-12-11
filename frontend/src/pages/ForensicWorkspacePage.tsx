import React, { useState } from 'react';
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
  Activity,
  AudioLines,
  Eye,
  Info,
  Microscope,
  ScanFace,
  ScanSearch,
  Waves,
} from 'lucide-react';
import type { AnalysisReport } from '../types/api';
import { PredictionBadge, QualityBadge } from '../components/StatusBadge';
import { EmptyState } from '../components/EmptyState';
import type { NavPage } from '../components/Layout';

interface ForensicWorkspacePageProps {
  report: AnalysisReport | null;
  onNavigate: (page: NavPage) => void;
}

type TabId = 'visual' | 'frequency' | 'facial' | 'temporal' | 'audio';

const TOOLTIP_STYLE = {
  backgroundColor: '#FAF9F5',
  borderColor: '#D8D5CC',
  borderRadius: '6px',
  color: '#202321',
  fontSize: '12px',
};

export const ForensicWorkspacePage: React.FC<ForensicWorkspacePageProps> = ({
  report,
  onNavigate,
}) => {
  const [activeTab, setActiveTab] = useState<TabId>('visual');

  if (!report) {
    return (
      <EmptyState
        icon={Microscope}
        title="No Active Investigation Case"
        description="Analyze a media file or open a previous case from Analysis History to examine visual attribution saliency maps, 2D FFT spectra, facial landmarks, temporal motion timelines, and audio spectrograms."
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

  const artifacts = report.forensic_artifacts;
  const facial = (artifacts?.facial_analysis ?? {}) as Record<string, unknown>;
  const audio = (artifacts?.audio_analysis ?? {}) as Record<string, unknown>;
  const radial = artifacts?.radial_frequency_profile ?? [];
  const timeline = artifacts?.temporal_timeline ?? [];
  const individualModels = report.detection_result.individual_models ?? [];

  const freqMod = report.adaptive_decision.module_executions.find(
    (m) => m.category === 'FREQUENCY'
  );
  const temporalMod = report.adaptive_decision.module_executions.find(
    (m) => m.module_id === 'motion_temporal_analysis' || m.module_id === 'frame_consistency_analysis'
  );

  const tabs: { id: TabId; label: string; icon: typeof Eye }[] = [
    { id: 'visual', label: 'Visual Analysis', icon: Eye },
    { id: 'frequency', label: 'Frequency Analysis', icon: Waves },
    { id: 'facial', label: 'Facial Analysis', icon: ScanFace },
    { id: 'temporal', label: 'Temporal Analysis', icon: Activity },
    { id: 'audio', label: 'Audio Analysis', icon: AudioLines },
  ];

  const geom = (facial.geometry as Record<string, unknown>) || {};
  const tex = (facial.texture_artifacts as Record<string, unknown>) || {};
  const stab = (facial.landmark_stability as Record<string, unknown>) || {};
  const bio = (facial.biological_signal as Record<string, unknown>) || {};
  const lipSync = (audio.lip_sync as Record<string, unknown>) || {};
  const audioSpec = (audio.spectral_metrics as Record<string, unknown>) || {};
  const audioPred = (audio.neural_prediction as Record<string, unknown>) || null;

  return (
    <div className="space-y-6">
      {/* Case Header Strip */}
      <div className="surface-card flex flex-col gap-3 p-5 md:flex-row md:items-center md:justify-between">
        <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <h2 className="section-heading truncate">{report.filename}</h2>
            <PredictionBadge prediction={report.detection_result.prediction} />
            <QualityBadge tier={report.quality_assessment.quality_classification} />
          </div>
          <p className="mt-1 font-mono text-[11.5px] text-muted-500">
            ID: {report.analysis_id} · {report.media_type.toUpperCase()} · {report.resolution}
          </p>
        </div>
        <button
          type="button"
          onClick={() => onNavigate('report')}
          className="btn-secondary shrink-0"
        >
          View Detection Report
        </button>
      </div>

      {/* Navigation Tabs */}
      <div className="border-b border-stone-300">
        <nav className="-mb-px flex flex-wrap gap-1" aria-label="Forensic investigation modules">
          {tabs.map((tab) => {
            const Icon = tab.icon;
            const active = activeTab === tab.id;
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setActiveTab(tab.id)}
                className={`inline-flex items-center gap-2 border-b-2 px-4 py-2.5 text-[13px] font-medium transition-colors duration-150 ${
                  active
                    ? 'border-copper-500 text-graphite-900'
                    : 'border-transparent text-muted-500 hover:border-stone-400 hover:text-graphite-900'
                }`}
              >
                <Icon
                  className={`h-4 w-4 ${active ? 'text-copper-600' : 'text-muted-400'}`}
                  strokeWidth={1.75}
                />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </nav>
      </div>

      {/* A. VISUAL ANALYSIS */}
      {activeTab === 'visual' && (
        <div className="space-y-6">
          <div className="flex items-start gap-2.5 rounded-md border border-semantic-infoBorder bg-semantic-infoBg px-4 py-3 text-[12.5px] text-semantic-infoText">
            <Info className="h-4 w-4 shrink-0 mt-0.5" />
            <span>
              Gradient × Input saliency maps visualize pixel regions that influenced neural model
              logits. They are model-attribution aids and do not constitute definitive proof of manipulation.
            </span>
          </div>

          <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
            <div className="surface-card p-5 lg:col-span-6 space-y-3">
              <h3 className="card-heading">Original Media Reference</h3>
              {report.preview_thumbnail_data_url ? (
                <div className="overflow-hidden rounded-md border border-stone-200 bg-graphite-900">
                  <img
                    src={report.preview_thumbnail_data_url}
                    alt="Original input reference"
                    className="max-h-[340px] w-full object-contain"
                  />
                </div>
              ) : (
                <div className="flex h-60 items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100 text-[13px] text-muted-500">
                  Preview thumbnail unavailable
                </div>
              )}
            </div>

            <div className="surface-card p-5 lg:col-span-6 space-y-3">
              <h3 className="card-heading">Gradient × Input Saliency Attribution</h3>
              {artifacts?.saliency_overlay_data_url ? (
                <>
                  <div className="overflow-hidden rounded-md border border-stone-200 bg-graphite-900">
                    <img
                      src={artifacts.saliency_overlay_data_url}
                      alt="Model attribution saliency overlay"
                      className="max-h-[340px] w-full object-contain"
                    />
                  </div>
                  <p className="font-mono text-[11px] text-muted-500">
                    {artifacts.saliency_method}
                  </p>
                </>
              ) : (
                <div className="flex h-60 items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100 px-6 text-center text-[13px] text-muted-500">
                  Attribution visualization unavailable (requires loaded PyTorch visual model weights).
                </div>
              )}
            </div>
          </div>

          {/* Visual Model Outputs & Metadata */}
          {individualModels.length > 0 && (
            <div className="surface-card overflow-hidden">
              <div className="border-b border-stone-200 px-5 py-3.5">
                <h3 className="card-heading">Model Outputs &amp; Architecture Metadata</h3>
              </div>
              <div className="overflow-x-auto">
                <table className="w-full text-left text-[12.5px]">
                  <thead className="border-b border-stone-200 bg-ivory-100/70">
                    <tr>
                      <th className="table-header-cell pl-5">Model Identifier</th>
                      <th className="table-header-cell">Architecture</th>
                      <th className="table-header-cell">Modality</th>
                      <th className="table-header-cell">Status</th>
                      <th className="table-header-cell">Prediction</th>
                      <th className="table-header-cell pr-5">Calibrated Fake Prob</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-stone-200">
                    {individualModels.map((im) => (
                      <tr key={im.model_key}>
                        <td className="px-4 py-3 pl-5 font-mono text-[12px] text-graphite-900">
                          {im.model_id}
                        </td>
                        <td className="px-4 py-3 font-mono text-[11.5px] text-muted-600">
                          {im.architecture}
                        </td>
                        <td className="px-4 py-3 font-mono text-[11.5px] text-muted-600">
                          {im.modality}
                        </td>
                        <td className="px-4 py-3 font-mono text-[11.5px] text-muted-600">
                          {im.status}
                        </td>
                        <td className="px-4 py-3 font-mono text-[12px] font-medium text-graphite-900">
                          {im.prediction
                            ? `${im.prediction} (${((im.confidence ?? 0) * 100).toFixed(1)}%)`
                            : '—'}
                        </td>
                        <td className="px-4 py-3 pr-5 font-mono text-[12px] text-graphite-900">
                          {im.calibrated_fake_probability !== null
                            ? `${(im.calibrated_fake_probability * 100).toFixed(1)}%`
                            : '—'}
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          )}

          {/* Face / ROI Crops & Suspicious Frames */}
          {report.detection_result.suspicious_findings.length > 0 && (
            <div className="surface-card p-6 space-y-4">
              <div>
                <h3 className="card-heading">
                  Examined {report.media_type === 'video' ? 'Suspicious Frames' : 'Face & Spatial ROI Crops'}
                </h3>
                <p className="text-[12.5px] text-muted-500">
                  Regions evaluated independently by the primary visual model
                </p>
              </div>
              <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                {report.detection_result.suspicious_findings.map((sf, idx) => (
                  <div
                    key={`${sf.label}-${idx}`}
                    className="overflow-hidden rounded-md border border-stone-300 bg-ivory-100/50"
                  >
                    {sf.thumbnail_data_url && (
                      <img
                        src={sf.thumbnail_data_url}
                        alt={sf.label}
                        className="h-44 w-full border-b border-stone-200 bg-graphite-900 object-cover"
                      />
                    )}
                    <div className="p-3.5 space-y-1">
                      <div className="flex items-center justify-between gap-2 text-[12.5px] font-semibold text-graphite-900">
                        <span className="truncate">{sf.label}</span>
                        {sf.fake_probability !== null && (
                          <span className="font-mono text-[11.5px] text-semantic-fakeText shrink-0">
                            {(sf.fake_probability * 100).toFixed(1)}% fake
                          </span>
                        )}
                      </div>
                      <p className="text-[12px] text-muted-600">{sf.note}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>
          )}
        </div>
      )}

      {/* B. FREQUENCY ANALYSIS */}
      {activeTab === 'frequency' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="surface-card p-5 lg:col-span-5 space-y-3">
            <h3 className="card-heading">2D FFT Log-Magnitude Spectrum</h3>
            {artifacts?.fft_spectrum_data_url ? (
              <>
                <div className="overflow-hidden rounded-md border border-stone-200 bg-graphite-900">
                  <img
                    src={artifacts.fft_spectrum_data_url}
                    alt="2D FFT magnitude spectrum"
                    className="max-h-[320px] w-full object-contain"
                  />
                </div>
                <p className="text-[12px] text-muted-500 leading-relaxed">
                  Center corresponds to low spatial frequencies (DC); outer regions capture high
                  frequencies where upsampling grids and compression artifacts manifest.
                </p>
              </>
            ) : (
              <div className="flex h-60 items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100 px-6 text-center text-[13px] text-muted-500">
                Frequency-domain analysis was skipped by the adaptive engine because compression or
                low resolution masks spectral signatures.
              </div>
            )}
          </div>

          <div className="surface-card p-5 lg:col-span-7 space-y-5">
            <div>
              <h3 className="card-heading">Radial Frequency Profile</h3>
              <p className="text-[12px] text-muted-500">
                Azimuthally averaged log-magnitude across 16 normalized spatial frequency bands
              </p>
            </div>
            {radial.length > 0 ? (
              <div className="h-64 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={radial} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E6E3DA" />
                    <XAxis dataKey="band" tick={{ fill: '#777D78', fontSize: 11 }} />
                    <YAxis tick={{ fill: '#777D78', fontSize: 11 }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Line
                      type="monotone"
                      dataKey="mean_log_magnitude"
                      name="Mean Log Magnitude"
                      stroke="#B8794B"
                      strokeWidth={2}
                      dot={{ r: 2.5, fill: '#202321' }}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="flex h-52 items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100 text-[13px] text-muted-500">
                No radial frequency profile computed for this route.
              </div>
            )}

            {freqMod && (
              <div className="surface-inset p-4 space-y-2 text-[12.5px]">
                <div className="font-semibold text-graphite-900">Frequency Observations</div>
                <p className="text-muted-600">{freqMod.summary}</p>
                <div className="grid grid-cols-2 gap-2 pt-1 sm:grid-cols-3">
                  {Object.entries(freqMod.metrics)
                    .filter(([, v]) => v !== null && typeof v !== 'object')
                    .slice(0, 6)
                    .map(([k, v]) => (
                      <div key={k} className="rounded border border-stone-200 bg-ivory-50 px-2.5 py-1.5">
                        <div className="font-mono text-[10px] text-muted-500 truncate">{k}</div>
                        <div className="font-mono text-[12px] font-medium text-graphite-900">
                          {String(v)}
                        </div>
                      </div>
                    ))}
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {/* C. FACIAL ANALYSIS */}
      {activeTab === 'facial' && (
        <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
          <div className="surface-card p-5 lg:col-span-5 space-y-3">
            <h3 className="card-heading">Face Bounding Box &amp; 5-Point Landmarks</h3>
            {artifacts?.landmark_overlay_data_url ? (
              <div className="overflow-hidden rounded-md border border-stone-200 bg-graphite-900">
                <img
                  src={artifacts.landmark_overlay_data_url}
                  alt="YuNet facial landmark overlay"
                  className="max-h-[340px] w-full object-contain"
                />
              </div>
            ) : (
              <div className="flex h-60 items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100 px-6 text-center text-[13px] text-muted-500">
                No prominent frontal face detected for landmark localization.
              </div>
            )}
            {typeof facial.summary === 'string' && (
              <p className="text-[12.5px] text-muted-600">{facial.summary}</p>
            )}
          </div>

          <div className="surface-card p-5 lg:col-span-7 space-y-5">
            <h3 className="card-heading">
              Facial Geometry, Boundary Texture &amp; Landmark Trajectory
            </h3>
            {Object.keys(geom).length + Object.keys(tex).length + Object.keys(stab).length > 0 ? (
              <div className="grid grid-cols-2 gap-3 sm:grid-cols-3">
                {[...Object.entries(geom), ...Object.entries(tex), ...Object.entries(stab)].map(
                  ([k, v]) => (
                    <div key={k} className="surface-inset p-3">
                      <div className="font-mono text-[10.5px] text-muted-500 truncate">{k}</div>
                      <div className="mt-1 font-mono text-[13px] font-semibold text-graphite-900">
                        {String(v)}
                      </div>
                    </div>
                  )
                )}
              </div>
            ) : (
              <p className="text-[13px] text-muted-500">
                No facial geometric measurements recorded because no frontal face was tracked.
              </p>
            )}

            <div className="rounded-md border border-semantic-inconclusiveBorder bg-semantic-inconclusiveBg p-4 text-[12.5px] space-y-1.5">
              <div className="flex items-center justify-between gap-2">
                <span className="font-semibold text-semantic-inconclusiveText">
                  Exploratory rPPG Biological Signal Check
                </span>
                <span className="rounded border border-semantic-inconclusiveBorder bg-ivory-50 px-2 py-0.5 font-mono text-[10px] font-medium text-semantic-inconclusiveText">
                  EXPLORATORY ONLY
                </span>
              </div>
              <p className="text-graphite-900">
                {String(
                  bio.note ??
                    'Exploratory green-channel pulse analysis requires multi-frame video with tracked faces.'
                )}
              </p>
              {bio.supported === true && (
                <p className="font-mono text-[11.5px] text-muted-600">
                  Cardiac Band Energy Ratio: {String(bio.cardiac_band_energy_ratio)} · Effective
                  Sampling: {String(bio.effective_sample_hz)} Hz
                </p>
              )}
            </div>
          </div>
        </div>
      )}

      {/* D. TEMPORAL ANALYSIS */}
      {activeTab === 'temporal' && (
        <div className="surface-card p-6 space-y-5">
          <div>
            <h3 className="card-heading">Frame Consistency, Optical Flow &amp; Video Timeline</h3>
            <p className="mt-0.5 text-[12.5px] text-muted-500">
              Correlates frame-level neural fake probability (%) with inter-frame pixel delta and
              dense optical flow magnitude across sampled timestamps.
            </p>
          </div>

          {timeline.length > 1 ? (
            <>
              <div className="h-72 w-full">
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={timeline} margin={{ top: 8, right: 20, left: -12, bottom: 5 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="#E6E3DA" />
                    <XAxis
                      dataKey="timestamp_seconds"
                      unit="s"
                      tick={{ fill: '#777D78', fontSize: 11 }}
                    />
                    <YAxis tick={{ fill: '#777D78', fontSize: 11 }} />
                    <Tooltip contentStyle={TOOLTIP_STYLE} />
                    <Legend wrapperStyle={{ fontSize: '12px' }} />
                    <Line
                      type="monotone"
                      dataKey="fake_probability_pct"
                      name="Deepfake Prob (%)"
                      stroke="#A84646"
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="pixel_delta"
                      name="Pixel Delta"
                      stroke="#526A7E"
                      strokeWidth={2}
                    />
                    <Line
                      type="monotone"
                      dataKey="optical_flow_magnitude"
                      name="Optical Flow Mag (px)"
                      stroke="#B8794B"
                      strokeWidth={2}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>

              {temporalMod && (
                <div className="surface-inset p-4 text-[12.5px] text-muted-600">
                  <strong className="font-semibold text-graphite-900">Temporal Module Summary:</strong>{' '}
                  {temporalMod.summary}
                </div>
              )}
            </>
          ) : (
            <div className="rounded-md border border-dashed border-stone-300 bg-ivory-100/60 px-6 py-10 text-center text-[13px] text-muted-500">
              Multi-frame temporal and optical-flow timelines apply to video uploads. Static images do
              not contain a temporal axis.
            </div>
          )}
        </div>
      )}

      {/* E. AUDIO ANALYSIS */}
      {activeTab === 'audio' && (
        <div className="space-y-6">
          {!audio.has_audio_track ? (
            <EmptyState
              icon={AudioLines}
              title="Audio Analysis Skipped"
              description={String(
                audio.summary ??
                  'No decodable audio stream was found in this media file. Audio spectrogram extraction, voice deepfake inference, and lip-sync checks were cleanly skipped.'
              )}
            />
          ) : (
            <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
              <div className="surface-card p-5 lg:col-span-6 space-y-4">
                <h3 className="card-heading">STFT Audio Spectrogram (16 kHz Mono)</h3>
                {artifacts?.audio_spectrogram_data_url ? (
                  <div className="overflow-hidden rounded-md border border-stone-200 bg-graphite-900">
                    <img
                      src={artifacts.audio_spectrogram_data_url}
                      alt="Audio STFT spectrogram"
                      className="max-h-[240px] w-full object-contain"
                    />
                  </div>
                ) : (
                  <div className="flex h-44 items-center justify-center rounded-md border border-dashed border-stone-300 bg-ivory-100 text-[13px] text-muted-500">
                    Spectrogram unavailable
                  </div>
                )}

                {Object.keys(audioSpec).length > 0 && (
                  <div className="grid grid-cols-3 gap-2.5">
                    <div className="surface-inset p-3">
                      <div className="text-[11px] text-muted-500">Spectral Centroid</div>
                      <div className="mt-1 font-mono text-[13px] font-semibold text-graphite-900">
                        {String(audioSpec.spectral_centroid_hz)} Hz
                      </div>
                    </div>
                    <div className="surface-inset p-3">
                      <div className="text-[11px] text-muted-500">Bandwidth &gt;4 kHz</div>
                      <div className="mt-1 font-mono text-[13px] font-semibold text-graphite-900">
                        {String(audioSpec.high_freq_above_4khz_ratio)}
                      </div>
                    </div>
                    <div className="surface-inset p-3">
                      <div className="text-[11px] text-muted-500">Spectral Flatness</div>
                      <div className="mt-1 font-mono text-[13px] font-semibold text-graphite-900">
                        {String(audioSpec.spectral_flatness)}
                      </div>
                    </div>
                  </div>
                )}
              </div>

              <div className="surface-card p-5 lg:col-span-6 space-y-4">
                <h3 className="card-heading">Voice Model Output &amp; Audio-Video Correlation</h3>
                <dl className="divide-y divide-stone-200 text-[13px]">
                  <div className="flex justify-between py-2.5">
                    <dt className="text-muted-500">Audio Track</dt>
                    <dd className="font-mono text-graphite-900">
                      {audio.is_silent
                        ? 'Present (Silent)'
                        : `Active (${String(audio.duration_seconds)}s · ${String(audio.rms_db)} dB)`}
                    </dd>
                  </div>
                  <div className="flex justify-between py-2.5">
                    <dt className="text-muted-500">Voice Classifier Output</dt>
                    <dd className="font-mono font-medium text-graphite-900">
                      {audioPred
                        ? `${String(audioPred.prediction)} (${(Number(audioPred.confidence) * 100).toFixed(1)}%)`
                        : String(audio.model_status ?? 'SKIPPED')}
                    </dd>
                  </div>
                  <div className="flex justify-between py-2.5">
                    <dt className="text-muted-500">Lip-Sync Correlation Status</dt>
                    <dd className="font-mono text-graphite-900">{String(lipSync.status ?? 'N/A')}</dd>
                  </div>
                  {lipSync.correlation !== null && lipSync.correlation !== undefined && (
                    <div className="flex justify-between py-2.5">
                      <dt className="text-muted-500">Envelope-to-Mouth Pearson r</dt>
                      <dd className="font-mono text-graphite-900">{String(lipSync.correlation)}</dd>
                    </div>
                  )}
                </dl>
                <p className="surface-inset p-3.5 text-[12.5px] text-muted-600">
                  {String(lipSync.note ?? audio.summary ?? '')}
                </p>
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
};
