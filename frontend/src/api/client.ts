import type {
  AnalysisReport,
  AsyncJobStatus,
  DatasetCatalogEntry,
  EvaluationRequest,
  EvaluationRunReport,
  FusionStrategy,
  HealthResponse,
  HistoryResponse,
  UploadResponse,
} from '../types/api';

const API_BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) || '';

async function parseError(res: Response): Promise<string> {
  try {
    const body = await res.json();
    if (typeof body?.detail === 'string') return body.detail;
    if (Array.isArray(body?.detail)) {
      return body.detail.map((d: { msg?: string }) => d.msg || 'Validation error').join('; ');
    }
  } catch {
    // ignore JSON parse failure
  }
  return `Request failed with status ${res.status}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${API_BASE}/api/health`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchHistory(limit = 100): Promise<HistoryResponse> {
  const res = await fetch(`${API_BASE}/api/history?limit=${limit}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchAnalysisResult(analysisId: string): Promise<AnalysisReport> {
  const res = await fetch(`${API_BASE}/api/results/${encodeURIComponent(analysisId)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function uploadMediaFile(file: File): Promise<UploadResponse> {
  const formData = new FormData();
  formData.append('file', file);

  const res = await fetch(`${API_BASE}/api/upload`, {
    method: 'POST',
    body: formData,
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function analyzeUploadedMedia(
  uploadId: string,
  fusionStrategy?: FusionStrategy
): Promise<AnalysisReport> {
  const res = await fetch(`${API_BASE}/api/analyze`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ upload_id: uploadId, fusion_strategy: fusionStrategy }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function analyzeUploadedMediaAsync(
  uploadId: string,
  fusionStrategy?: FusionStrategy
): Promise<AsyncJobStatus> {
  const res = await fetch(`${API_BASE}/api/analyze/async`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ upload_id: uploadId, fusion_strategy: fusionStrategy }),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchJobStatus(jobId: string): Promise<AsyncJobStatus> {
  const res = await fetch(`${API_BASE}/api/jobs/${encodeURIComponent(jobId)}`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function deleteAnalysisResult(analysisId: string): Promise<void> {
  const res = await fetch(`${API_BASE}/api/results/${encodeURIComponent(analysisId)}`, {
    method: 'DELETE',
  });
  if (!res.ok) throw new Error(await parseError(res));
}

export function getDownloadReportUrl(analysisId: string, format: 'json' | 'markdown'): string {
  return `${API_BASE}/api/results/${encodeURIComponent(analysisId)}/download?format=${format}`;
}

export async function fetchDatasets(): Promise<DatasetCatalogEntry[]> {
  const res = await fetch(`${API_BASE}/api/datasets`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function fetchEvaluationRuns(): Promise<EvaluationRunReport[]> {
  const res = await fetch(`${API_BASE}/api/evaluation/runs`);
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export async function triggerEvaluationRun(
  payload: EvaluationRequest
): Promise<EvaluationRunReport> {
  const res = await fetch(`${API_BASE}/api/evaluation/run`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(payload),
  });
  if (!res.ok) throw new Error(await parseError(res));
  return res.json();
}

export function getDownloadEvaluationUrl(runId: string, format: 'json' | 'markdown'): string {
  return `${API_BASE}/api/evaluation/runs/${encodeURIComponent(runId)}/download?format=${format}`;
}

export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  const kb = bytes / 1024;
  if (kb < 1024) return `${kb.toFixed(1)} KB`;
  return `${(kb / 1024).toFixed(2)} MB`;
}

export function formatTimestamp(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) return iso;
  return date.toLocaleString(undefined, {
    year: 'numeric',
    month: 'short',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}
