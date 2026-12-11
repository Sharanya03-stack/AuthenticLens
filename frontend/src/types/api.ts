export type MediaType = 'image' | 'video';
export type QualityTier = 'HIGH QUALITY' | 'MEDIUM QUALITY' | 'LOW QUALITY';
export type PredictionLabel =
  | 'REAL'
  | 'DEEPFAKE'
  | 'INCONCLUSIVE'
  | 'MODEL NOT CONFIGURED'
  | 'UNAVAILABLE';
export type ModuleStatus = 'EXECUTED' | 'SKIPPED' | 'NOT_AVAILABLE' | 'FAILED';
export type FusionStrategy =
  | 'quality_weighted'
  | 'reliability_calibrated'
  | 'conservative_consensus';

export interface UploadResponse {
  upload_id: string;
  filename: string;
  media_type: MediaType;
  mime_type: string;
  file_size_bytes: number;
  width: number;
  height: number;
  duration_seconds: number | null;
  fps: number | null;
  frame_count: number | null;
  uploaded_at: string;
}

export interface CompressionIndicators {
  blockiness_score: number;
  noise_level: number;
  bits_per_pixel: number | null;
  brightness_mean: number;
  contrast_std: number;
  dynamic_range_score: number;
  compression_severity: 'LOW' | 'MODERATE' | 'HIGH';
}

export interface TemporalQualityIndicators {
  sampled_frames: number;
  mean_sharpness: number;
  sharpness_std: number;
  temporal_consistency_score: number;
  mean_motion_magnitude: number;
  exposure_stability_score: number;
  fps: number;
  duration_seconds: number;
  has_audio_track: boolean;
}

export interface QualityAssessmentResult {
  resolution_width: number;
  resolution_height: number;
  resolution_label: string;
  megapixels: number;
  file_size_bytes: number;
  laplacian_variance: number;
  blur_score: number;
  blur_level: 'SHARP' | 'MODERATELY BLURRED' | 'HEAVILY BLURRED';
  composite_quality_score: number;
  quality_classification: QualityTier;
  classification_rationale: string;
  authenticity_disclaimer: string;
  compression_indicators: CompressionIndicators;
  temporal_indicators: TemporalQualityIndicators | null;
  thresholds_used: Record<string, number>;
}

export interface AdaptiveModuleExecution {
  module_id: string;
  module_name: string;
  category: 'VISUAL' | 'FREQUENCY' | 'FACIAL' | 'TEMPORAL' | 'BEHAVIORAL' | 'AUDIO';
  status: ModuleStatus;
  selection_reason: string;
  summary: string;
  reliability_score?: number;
  metrics: Record<string, unknown>;
}

export interface AdaptiveRoutingDecision {
  input_quality: QualityTier;
  media_type: MediaType;
  available_modalities?: string[];
  route_id: string;
  route_name: string;
  selection_reason: string;
  activated_modules: string[];
  module_executions: AdaptiveModuleExecution[];
  processing_status: 'COMPLETED' | 'COMPLETED_WITH_LIMITATIONS' | 'FAILED';
}

export interface ModelInfo {
  status: 'READY' | 'MODEL_NOT_CONFIGURED' | 'LOAD_ERROR';
  model_id: string;
  architecture: string;
  framework: string;
  device: string;
  modality?: 'VISUAL' | 'AUDIO';
  labels: string[];
  message: string;
}

export interface IndividualModelPrediction {
  model_key: string;
  model_id: string;
  architecture: string;
  modality: 'VISUAL' | 'AUDIO';
  status: 'EXECUTED' | 'MODEL_NOT_CONFIGURED' | 'SKIPPED' | 'FAILED';
  prediction: 'REAL' | 'DEEPFAKE' | null;
  confidence: number | null;
  real_probability: number | null;
  fake_probability: number | null;
  reliability_weight: number;
  calibrated_fake_probability: number | null;
  frames_evaluated: number;
  note: string;
}

export interface FusionWeightEntry {
  model_key: string;
  model_id: string;
  modality: string;
  raw_fake_prob: number;
  calibrated_fake_prob: number;
  raw_weight: number;
  normalized_weight: number;
  reliability_reason: string;
}

export interface FusionResult {
  strategy: FusionStrategy;
  final_prediction: PredictionLabel;
  fused_confidence: number | null;
  fused_probabilities: Record<string, number>;
  effective_reliability: number;
  models_contributing: number;
  inter_model_agreement: number | null;
  is_inconclusive: boolean;
  inconclusive_reason: string | null;
  explanation: string;
  weight_breakdown: FusionWeightEntry[];
  calibration_note: string;
}

export interface SuspiciousFinding {
  finding_type: 'FRAME' | 'REGION';
  label: string;
  timestamp_seconds: number | null;
  frame_index: number | null;
  bbox: number[] | null;
  fake_probability: number | null;
  real_probability: number | null;
  note: string;
  thumbnail_data_url: string | null;
}

export interface ExplainableEvidenceItem {
  finding_id: string;
  what_detected: string;
  detecting_module: string;
  why_suspicious: string;
  reliability_assessment: string;
  reliability_score: number;
  limitations: string;
  is_definitive_proof: boolean;
}

export interface ForensicArtifacts {
  saliency_overlay_data_url: string | null;
  saliency_method: string | null;
  fft_spectrum_data_url: string | null;
  radial_frequency_profile: { band: number; mean_log_magnitude: number }[];
  landmark_overlay_data_url: string | null;
  audio_spectrogram_data_url: string | null;
  temporal_timeline: {
    frame_index: number;
    timestamp_seconds: number;
    sharpness?: number;
    histogram_similarity?: number;
    pixel_delta?: number;
    optical_flow_magnitude?: number;
    fake_probability_pct?: number;
  }[];
  facial_analysis: Record<string, unknown>;
  audio_analysis: Record<string, unknown>;
  explainability_items: ExplainableEvidenceItem[];
  forensic_disclaimer: string;
}

export interface FramePrediction {
  frame_index: number;
  timestamp_seconds: number;
  prediction: string;
  confidence?: number;
  real_probability: number;
  fake_probability: number;
}

export interface DeepfakeModelOutput {
  inference_available: boolean;
  prediction: PredictionLabel;
  confidence: number | null;
  probabilities: Record<string, number>;
  aggregation_method: string | null;
  frames_evaluated: number;
  frame_predictions: FramePrediction[];
  suspicious_findings: SuspiciousFinding[];
  model_info: ModelInfo;
  individual_models?: IndividualModelPrediction[];
  fusion?: FusionResult | null;
  reliability_note: string;
}

export interface AnalysisReport {
  analysis_id: string;
  created_at: string;
  filename: string;
  media_type: MediaType;
  mime_type: string;
  file_size_bytes: number;
  resolution: string;
  quality_assessment: QualityAssessmentResult;
  adaptive_decision: AdaptiveRoutingDecision;
  detection_result: DeepfakeModelOutput;
  forensic_artifacts?: ForensicArtifacts;
  processing_time_ms: number;
  analysis_limitations: string[];
  preview_thumbnail_data_url: string | null;
}

export interface HistoryItem {
  analysis_id: string;
  created_at: string;
  filename: string;
  media_type: MediaType;
  resolution: string;
  file_size_bytes: number;
  quality_classification: QualityTier;
  composite_quality_score: number;
  adaptive_route_name: string;
  prediction: PredictionLabel;
  confidence: number | null;
  processing_time_ms: number;
}

export interface DashboardStats {
  total_analyzed: number;
  real_predictions: number;
  deepfake_predictions: number;
  inconclusive_predictions?: number;
  unavailable_predictions: number;
  quality_distribution: Record<string, number>;
  media_type_distribution: Record<string, number>;
  route_distribution: Record<string, number>;
  average_processing_time_ms: number;
}

export interface HistoryResponse {
  stats: DashboardStats;
  items: HistoryItem[];
}

export interface AsyncJobStatus {
  job_id: string;
  upload_id: string;
  status: 'QUEUED' | 'RUNNING' | 'COMPLETED' | 'FAILED';
  stage: string;
  progress_pct: number;
  created_at: string;
  updated_at: string;
  analysis_id: string | null;
  error: string | null;
}

export interface DatasetCatalogEntry {
  dataset_id: string;
  name: string;
  modalities: string[];
  generators_covered: string[];
  access_type: 'GATED_ACADEMIC' | 'PUBLIC_TERMS' | 'COMPETITION_TERMS' | 'LOCAL_CUSTOM';
  license_and_terms: string;
  official_url: string;
  leakage_prevention_policy: string;
  local_status: 'AVAILABLE_LOCALLY' | 'NOT_INSTALLED';
  local_sample_count: number;
  splits_available: string[];
}

export interface EvaluationRequest {
  dataset_id: string;
  split: 'test' | 'val' | 'train' | 'all';
  max_samples: number;
  conditions: (
    | 'original'
    | 'medium_resolution'
    | 'low_resolution'
    | 'heavy_compression'
    | 'gaussian_noise'
  )[];
  fusion_strategy: FusionStrategy;
  holdout_generator?: string | null;
}

export interface ConfusionMatrixData {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
}

export interface StrategyMetrics {
  strategy_name: string;
  samples_evaluated: number;
  conclusive_samples: number;
  inconclusive_samples: number;
  accuracy: number | null;
  precision: number | null;
  recall: number | null;
  f1_score: number | null;
  roc_auc: number | null;
  fpr: number | null;
  fnr: number | null;
  avg_inference_ms: number;
  peak_memory_mb: number;
  confusion_matrix: ConfusionMatrixData;
  roc_curve: { fpr: number; tpr: number; threshold: number }[];
}

export interface ConditionComparison {
  condition: string;
  description: string;
  fixed_strategy: StrategyMetrics;
  adaptive_strategy: StrategyMetrics;
  quality_tier_breakdown: Record<string, number>;
}

export interface EvaluationRunReport {
  run_id: string;
  created_at: string;
  dataset_id: string;
  dataset_name: string;
  split: string;
  holdout_generator: string | null;
  fusion_strategy: FusionStrategy;
  total_base_samples: number;
  models_used: string[];
  conditions: ConditionComparison[];
  summary_notes: string[];
}

export interface HealthResponse {
  status: 'ok';
  service: string;
  version: string;
  runtime: {
    opencv: string;
    numpy: string;
    pytorch: string;
    cuda_available: boolean;
    yunet_face_landmarks?: boolean;
  };
  model: ModelInfo;
  models_registry?: ModelInfo[];
  quality_thresholds: Record<string, number>;
}
