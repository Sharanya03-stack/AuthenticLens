import React, { useEffect, useRef, useState } from 'react';
import {
  AlertCircle,
  Check,
  FileImage,
  FileVideo,
  Loader2,
  ScanSearch,
  Trash2,
  Upload,
} from 'lucide-react';
import {
  analyzeUploadedMedia,
  analyzeUploadedMediaAsync,
  fetchAnalysisResult,
  fetchJobStatus,
  formatBytes,
  uploadMediaFile,
} from '../api/client';
import type { AnalysisReport, FusionStrategy, UploadResponse } from '../types/api';

interface MediaAnalysisPageProps {
  onAnalysisComplete: (report: AnalysisReport) => void;
}

type PipelineStage = 'idle' | 'uploading' | 'analyzing' | 'done' | 'error';

const ACCEPTED_TYPES = '.jpg,.jpeg,.png,.webp,.bmp,.mp4,.avi,.mov,.mkv,.webm';

export const MediaAnalysisPage: React.FC<MediaAnalysisPageProps> = ({
  onAnalysisComplete,
}) => {
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [dragActive, setDragActive] = useState(false);
  const [stage, setStage] = useState<PipelineStage>('idle');
  const [uploadMeta, setUploadMeta] = useState<UploadResponse | null>(null);
  const [errorMessage, setErrorMessage] = useState<string | null>(null);
  const [fusionStrategy, setFusionStrategy] = useState<FusionStrategy>('quality_weighted');
  const [useAsyncWorker, setUseAsyncWorker] = useState<boolean>(true);
  const [jobStageText, setJobStageText] = useState<string>('');
  const [jobProgress, setJobProgress] = useState<number>(0);

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl(null);
      return;
    }
    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [selectedFile]);

  const handleFileChosen = (file: File | undefined) => {
    if (!file) return;
    setErrorMessage(null);
    setUploadMeta(null);
    setStage('idle');
    setJobProgress(0);
    setJobStageText('');
    setSelectedFile(file);
  };

  const handleDrop = (e: React.DragEvent<HTMLDivElement>) => {
    e.preventDefault();
    e.stopPropagation();
    setDragActive(false);
    handleFileChosen(e.dataTransfer.files?.[0]);
  };

  const handleClear = () => {
    setSelectedFile(null);
    setUploadMeta(null);
    setErrorMessage(null);
    setStage('idle');
    setJobProgress(0);
    setJobStageText('');
    if (inputRef.current) inputRef.current.value = '';
  };

  const handleAnalyze = async () => {
    if (!selectedFile) return;
    setErrorMessage(null);

    try {
      setStage('uploading');
      setJobStageText('Validating file signature and media structure');
      setJobProgress(10);
      const uploaded = await uploadMediaFile(selectedFile);
      setUploadMeta(uploaded);

      setStage('analyzing');

      if (useAsyncWorker || uploaded.media_type === 'video') {
        const job = await analyzeUploadedMediaAsync(uploaded.upload_id, fusionStrategy);
        setJobStageText(job.stage);
        setJobProgress(job.progress_pct);

        let current = job;
        while (current.status === 'QUEUED' || current.status === 'RUNNING') {
          await new Promise((resolve) => setTimeout(resolve, 650));
          current = await fetchJobStatus(job.job_id);
          setJobStageText(current.stage);
          setJobProgress(current.progress_pct);
        }

        if (current.status === 'FAILED' || !current.analysis_id) {
          throw new Error(current.error || 'Background analysis job failed.');
        }

        const report = await fetchAnalysisResult(current.analysis_id);
        setJobProgress(100);
        setStage('done');
        onAnalysisComplete(report);
      } else {
        setJobStageText('Executing quality assessment, adaptive routing, and forensic inference');
        setJobProgress(55);
        const report = await analyzeUploadedMedia(uploaded.upload_id, fusionStrategy);
        setJobProgress(100);
        setStage('done');
        onAnalysisComplete(report);
      }
    } catch (err) {
      setStage('error');
      setErrorMessage(err instanceof Error ? err.message : 'Unexpected analysis error.');
    }
  };

  const isVideo =
    selectedFile?.type.startsWith('video/') ||
    /\.(mp4|avi|mov|mkv|webm)$/i.test(selectedFile?.name ?? '');
  const isBusy = stage === 'uploading' || stage === 'analyzing';

  // Map authentic backend progress thresholds to the 6 documented forensic pipeline stages
  const progressStages = [
    { label: 'Media ingestion', threshold: 10 },
    { label: 'Quality assessment', threshold: 30 },
    { label: 'Adaptive route selection', threshold: 50 },
    { label: 'Forensic analysis', threshold: 65 },
    { label: 'Evidence fusion', threshold: 85 },
    { label: 'Report generation', threshold: 95 },
  ];

  const getStepState = (idx: number): 'pending' | 'active' | 'done' => {
    if (stage === 'done') return 'done';
    if (!isBusy) return 'pending';
    const cur = progressStages[idx];
    const next = progressStages[idx + 1];
    if (next && jobProgress >= next.threshold) return 'done';
    if (jobProgress >= cur.threshold) return 'active';
    return 'pending';
  };

  return (
    <div className="space-y-6">
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12">
        {/* Upload & Configuration Workspace */}
        <div className="surface-card p-6 lg:col-span-7 space-y-5">
          <div>
            <h2 className="card-heading">Upload Media for Forensic Analysis</h2>
            <p className="mt-0.5 text-[13px] text-muted-500">
              Upload an image or video to evaluate its authenticity using adaptive forensic analysis.
            </p>
          </div>

          <div
            onDragOver={(e) => {
              e.preventDefault();
              setDragActive(true);
            }}
            onDragLeave={() => setDragActive(false)}
            onDrop={handleDrop}
            onClick={() => !isBusy && inputRef.current?.click()}
            className={`cursor-pointer rounded-lg border-2 border-dashed px-6 py-10 text-center transition-colors duration-150 ${
              dragActive
                ? 'border-copper-500 bg-copper-50/70'
                : 'border-stone-300 bg-ivory-100/60 hover:border-stone-400 hover:bg-ivory-100'
            } ${isBusy ? 'pointer-events-none opacity-60' : ''}`}
          >
            <input
              ref={inputRef}
              type="file"
              accept={ACCEPTED_TYPES}
              className="hidden"
              onChange={(e) => handleFileChosen(e.target.files?.[0])}
            />
            <div className="mx-auto mb-3 flex h-11 w-11 items-center justify-center rounded-md border border-stone-300 bg-ivory-50 text-graphite-900">
              <Upload className="h-5 w-5" strokeWidth={1.75} />
            </div>
            <p className="text-[14px] font-medium text-graphite-900">
              Drag and drop a media file here, or{' '}
              <span className="text-copper-600 underline underline-offset-2">browse files</span>
            </p>
            <p className="mt-1.5 text-[12px] text-muted-500">
              Images: JPG, PNG, WEBP, BMP (up to 15 MB) · Videos: MP4, AVI, MOV, MKV, WEBM (up to 50 MB)
            </p>
          </div>

          {errorMessage && (
            <div className="flex items-start gap-3 rounded-md border border-semantic-fakeBorder bg-semantic-fakeBg px-4 py-3 text-[13px] text-semantic-fakeText">
              <AlertCircle className="h-4 w-4 shrink-0 mt-0.5" />
              <div>
                <p className="font-semibold">Validation or Processing Error</p>
                <p className="mt-0.5">{errorMessage}</p>
              </div>
            </div>
          )}

          {/* Selected File Details */}
          {selectedFile && (
            <div className="surface-inset p-4 space-y-3">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-3 min-w-0">
                  <div className="flex h-9 w-9 items-center justify-center rounded-md border border-stone-300 bg-ivory-50 text-graphite-900 shrink-0">
                    {isVideo ? (
                      <FileVideo className="h-4 w-4" strokeWidth={1.75} />
                    ) : (
                      <FileImage className="h-4 w-4" strokeWidth={1.75} />
                    )}
                  </div>
                  <div className="min-w-0">
                    <p className="truncate text-[13.5px] font-medium text-graphite-900">
                      {selectedFile.name}
                    </p>
                    <p className="font-mono text-[11.5px] text-muted-500">
                      {formatBytes(selectedFile.size)} · {selectedFile.type || (isVideo ? 'video' : 'image')}
                    </p>
                  </div>
                </div>
                <button
                  type="button"
                  onClick={handleClear}
                  disabled={isBusy}
                  className="rounded-md p-2 text-muted-500 transition-colors hover:bg-ivory-200 hover:text-semantic-fakeText disabled:opacity-40"
                  title="Remove selected file"
                >
                  <Trash2 className="h-4 w-4" />
                </button>
              </div>

              {uploadMeta && (
                <div className="grid grid-cols-2 gap-3 border-t border-stone-200 pt-3 text-[12px] sm:grid-cols-4">
                  <div>
                    <span className="block text-muted-500">Media Type</span>
                    <span className="font-mono font-medium uppercase text-graphite-900">
                      {uploadMeta.media_type}
                    </span>
                  </div>
                  <div>
                    <span className="block text-muted-500">Resolution</span>
                    <span className="font-mono font-medium text-graphite-900">
                      {uploadMeta.width}×{uploadMeta.height}
                    </span>
                  </div>
                  <div>
                    <span className="block text-muted-500">Verified MIME</span>
                    <span className="font-mono font-medium text-graphite-900">
                      {uploadMeta.mime_type}
                    </span>
                  </div>
                  {uploadMeta.duration_seconds !== null && (
                    <div>
                      <span className="block text-muted-500">Duration / FPS</span>
                      <span className="font-mono font-medium text-graphite-900">
                        {uploadMeta.duration_seconds}s · {uploadMeta.fps} fps
                      </span>
                    </div>
                  )}
                </div>
              )}
            </div>
          )}

          {/* Analysis Controls */}
          <div className="surface-inset grid grid-cols-1 gap-4 p-4 sm:grid-cols-2">
            <div>
              <label htmlFor="fusion-strategy" className="block text-[12.5px] font-medium text-graphite-900 mb-1.5">
                Evidence Fusion Strategy
              </label>
              <select
                id="fusion-strategy"
                value={fusionStrategy}
                onChange={(e) => setFusionStrategy(e.target.value as FusionStrategy)}
                disabled={isBusy}
                className="field-input w-full text-[13px]"
              >
                <option value="quality_weighted">Quality-Weighted Fusion (Default)</option>
                <option value="reliability_calibrated">Reliability-Calibrated (Logit Scaling)</option>
                <option value="conservative_consensus">Conservative Consensus (High Abstention)</option>
              </select>
            </div>

            <div className="flex flex-col justify-center">
              <label className="inline-flex items-center gap-2.5 cursor-pointer text-[13px] font-medium text-graphite-900">
                <input
                  type="checkbox"
                  checked={useAsyncWorker}
                  onChange={(e) => setUseAsyncWorker(e.target.checked)}
                  disabled={isBusy}
                  className="h-4 w-4 rounded border-stone-400 text-copper-500 focus:ring-copper-500"
                />
                <span>Background Async Processing</span>
              </label>
              <p className="mt-1 pl-6 text-[11.5px] text-muted-500">
                Recommended for videos; polls live backend job progress via{' '}
                <code className="font-mono">/api/analyze/async</code>.
              </p>
            </div>
          </div>

          <div className="flex flex-wrap items-center justify-end gap-2.5 pt-1">
            {selectedFile && (
              <button type="button" onClick={handleClear} disabled={isBusy} className="btn-secondary">
                Remove File
              </button>
            )}
            <button
              type="button"
              onClick={handleAnalyze}
              disabled={!selectedFile || isBusy}
              className="btn-accent min-w-[180px]"
            >
              {isBusy ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" />
                  <span>{stage === 'uploading' ? 'Uploading...' : 'Analyzing...'}</span>
                </>
              ) : (
                <>
                  <ScanSearch className="h-4 w-4" />
                  <span>Start Analysis</span>
                </>
              )}
            </button>
          </div>
        </div>

        {/* Preview Panel */}
        <div className="surface-card flex flex-col p-6 lg:col-span-5">
          <h2 className="card-heading mb-3">Media Preview</h2>
          <div className="flex flex-1 min-h-[280px] items-center justify-center overflow-hidden rounded-md border border-stone-200 bg-ivory-100/70">
            {previewUrl ? (
              isVideo ? (
                <video src={previewUrl} controls className="max-h-[340px] w-full object-contain" />
              ) : (
                <img
                  src={previewUrl}
                  alt="Selected media preview"
                  className="max-h-[340px] w-full object-contain"
                />
              )
            ) : (
              <div className="px-6 py-8 text-center">
                <p className="text-[13.5px] font-medium text-muted-600">No media selected</p>
                <p className="mt-1 text-[12px] text-muted-500">
                  Preview renders locally before submitting to the validation endpoint.
                </p>
              </div>
            )}
          </div>
          <p className="mt-3 text-[11.5px] text-muted-500">
            Files are decoded read-only, validated by magic bytes, and removed from temporary storage
            immediately after analysis concludes.
          </p>
        </div>
      </div>

      {/* Processing Stages Tracker */}
      <section className="surface-card p-6 space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="card-heading">Forensic Processing Pipeline</h2>
            <p className="mt-0.5 text-[12.5px] text-muted-500">
              {isBusy && jobStageText
                ? `Current backend state: ${jobStageText}`
                : stage === 'done'
                ? 'All pipeline stages completed.'
                : 'Stage progress updates directly from backend upload and analysis job states.'}
            </p>
          </div>
          {(isBusy || stage === 'done') && (
            <span className="font-mono text-[12px] font-medium text-graphite-900">
              {jobProgress}%
            </span>
          )}
        </div>

        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-6">
          {progressStages.map((step, idx) => {
            const state = getStepState(idx);
            return (
              <div
                key={step.label}
                className={`rounded-md border px-3 py-2.5 text-[12.5px] transition-colors ${
                  state === 'done'
                    ? 'border-semantic-realBorder bg-semantic-realBg text-semantic-realText'
                    : state === 'active'
                    ? 'border-copper-500 bg-copper-50 text-graphite-900'
                    : 'border-stone-200 bg-ivory-100/60 text-muted-500'
                }`}
              >
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[10.5px]">0{idx + 1}</span>
                  {state === 'done' ? (
                    <Check className="h-3.5 w-3.5" />
                  ) : state === 'active' ? (
                    <Loader2 className="h-3.5 w-3.5 animate-spin text-copper-600" />
                  ) : null}
                </div>
                <div className="mt-1 font-medium leading-snug">{step.label}</div>
              </div>
            );
          })}
        </div>
      </section>
    </div>
  );
};
