"""Pydantic schemas for REST API requests, forensic reports, XAI, fusion, and evaluation."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


MediaType = Literal["image", "video"]
QualityTier = Literal["HIGH QUALITY", "MEDIUM QUALITY", "LOW QUALITY"]
PredictionLabel = Literal["REAL", "DEEPFAKE", "INCONCLUSIVE", "MODEL NOT CONFIGURED", "UNAVAILABLE"]
ModuleStatus = Literal["EXECUTED", "SKIPPED", "NOT_AVAILABLE", "FAILED"]
FusionStrategy = Literal["quality_weighted", "reliability_calibrated", "conservative_consensus"]


class UploadResponse(BaseModel):
    upload_id: str
    filename: str
    media_type: MediaType
    mime_type: str
    file_size_bytes: int
    width: int
    height: int
    duration_seconds: Optional[float] = None
    fps: Optional[float] = None
    frame_count: Optional[int] = None
    uploaded_at: str


class AnalyzeRequest(BaseModel):
    upload_id: str = Field(..., min_length=8, max_length=64)
    fusion_strategy: Optional[FusionStrategy] = None


class CompressionIndicators(BaseModel):
    blockiness_score: float = Field(
        ..., description="8x8 block boundary artifact index (0=clean, 1=heavy blocking)"
    )
    noise_level: float = Field(
        ..., description="Estimated high-frequency sensor/compression noise std"
    )
    bits_per_pixel: Optional[float] = Field(
        None, description="File size relative to uncompressed pixel count"
    )
    brightness_mean: float
    contrast_std: float
    dynamic_range_score: float = Field(..., ge=0.0, le=100.0)
    compression_severity: Literal["LOW", "MODERATE", "HIGH"]


class TemporalQualityIndicators(BaseModel):
    sampled_frames: int
    mean_sharpness: float
    sharpness_std: float
    temporal_consistency_score: float = Field(..., ge=0.0, le=100.0)
    mean_motion_magnitude: float
    exposure_stability_score: float = Field(..., ge=0.0, le=100.0)
    fps: float
    duration_seconds: float
    has_audio_track: bool


class QualityAssessmentResult(BaseModel):
    resolution_width: int
    resolution_height: int
    resolution_label: str
    megapixels: float
    file_size_bytes: int
    laplacian_variance: float
    blur_score: float = Field(
        ..., ge=0.0, le=100.0, description="0 = sharp, 100 = severely blurred"
    )
    blur_level: Literal["SHARP", "MODERATELY BLURRED", "HEAVILY BLURRED"]
    composite_quality_score: float = Field(..., ge=0.0, le=100.0)
    quality_classification: QualityTier
    classification_rationale: str
    authenticity_disclaimer: str
    compression_indicators: CompressionIndicators
    temporal_indicators: Optional[TemporalQualityIndicators] = None
    thresholds_used: Dict[str, Any]


class AdaptiveModuleExecution(BaseModel):
    module_id: str
    module_name: str
    category: Literal["VISUAL", "FREQUENCY", "FACIAL", "TEMPORAL", "BEHAVIORAL", "AUDIO"]
    status: ModuleStatus
    selection_reason: str
    summary: str
    reliability_score: float = Field(default=1.0, ge=0.0, le=1.0)
    metrics: Dict[str, Any] = Field(default_factory=dict)


class AdaptiveRoutingDecision(BaseModel):
    input_quality: QualityTier
    media_type: MediaType
    available_modalities: List[str] = Field(default_factory=list)
    route_id: str
    route_name: str
    selection_reason: str
    activated_modules: List[str]
    module_executions: List[AdaptiveModuleExecution]
    processing_status: Literal["COMPLETED", "COMPLETED_WITH_LIMITATIONS", "FAILED"]


class ModelInfo(BaseModel):
    status: Literal["READY", "MODEL_NOT_CONFIGURED", "LOAD_ERROR"]
    model_id: str
    architecture: str
    framework: str
    device: str
    modality: Literal["VISUAL", "AUDIO"] = "VISUAL"
    labels: List[str] = Field(default_factory=list)
    message: str


class IndividualModelPrediction(BaseModel):
    model_key: str
    model_id: str
    architecture: str
    modality: Literal["VISUAL", "AUDIO"]
    status: Literal["EXECUTED", "MODEL_NOT_CONFIGURED", "SKIPPED", "FAILED"]
    prediction: Optional[Literal["REAL", "DEEPFAKE"]] = None
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    real_probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    fake_probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    reliability_weight: float = Field(default=0.0, ge=0.0, le=1.0)
    calibrated_fake_probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    frames_evaluated: int = 0
    note: str = ""


class FusionResult(BaseModel):
    strategy: FusionStrategy
    final_prediction: PredictionLabel
    fused_confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    fused_probabilities: Dict[str, float] = Field(default_factory=dict)
    effective_reliability: float = Field(default=0.0, ge=0.0, le=1.0)
    models_contributing: int = 0
    inter_model_agreement: Optional[float] = Field(None, ge=0.0, le=1.0)
    is_inconclusive: bool = False
    inconclusive_reason: Optional[str] = None
    explanation: str
    weight_breakdown: List[Dict[str, Any]] = Field(default_factory=list)
    calibration_note: str


class SuspiciousFinding(BaseModel):
    finding_type: Literal["FRAME", "REGION"]
    label: str
    timestamp_seconds: Optional[float] = None
    frame_index: Optional[int] = None
    bbox: Optional[List[int]] = None  # [x, y, w, h]
    fake_probability: Optional[float] = None
    real_probability: Optional[float] = None
    note: str
    thumbnail_data_url: Optional[str] = None


class ExplainableEvidenceItem(BaseModel):
    finding_id: str
    what_detected: str
    detecting_module: str
    why_suspicious: str
    reliability_assessment: str
    reliability_score: float = Field(..., ge=0.0, le=1.0)
    limitations: str
    is_definitive_proof: bool = False


class ForensicArtifacts(BaseModel):
    saliency_overlay_data_url: Optional[str] = None
    saliency_method: Optional[str] = None
    fft_spectrum_data_url: Optional[str] = None
    radial_frequency_profile: List[Dict[str, float]] = Field(default_factory=list)
    landmark_overlay_data_url: Optional[str] = None
    audio_spectrogram_data_url: Optional[str] = None
    temporal_timeline: List[Dict[str, Any]] = Field(default_factory=list)
    facial_analysis: Dict[str, Any] = Field(default_factory=dict)
    audio_analysis: Dict[str, Any] = Field(default_factory=dict)
    explainability_items: List[ExplainableEvidenceItem] = Field(default_factory=list)
    forensic_disclaimer: str = (
        "Visual attribution maps, spectral profiles, and temporal charts are model-level "
        "explanations to support analyst review and do NOT constitute definitive forensic proof."
    )


class DeepfakeModelOutput(BaseModel):
    inference_available: bool
    prediction: PredictionLabel
    confidence: Optional[float] = Field(None, ge=0.0, le=1.0)
    probabilities: Dict[str, float] = Field(default_factory=dict)
    aggregation_method: Optional[str] = None
    frames_evaluated: int = 0
    frame_predictions: List[Dict[str, Any]] = Field(default_factory=list)
    suspicious_findings: List[SuspiciousFinding] = Field(default_factory=list)
    model_info: ModelInfo
    individual_models: List[IndividualModelPrediction] = Field(default_factory=list)
    fusion: Optional[FusionResult] = None
    reliability_note: str


class AnalysisReport(BaseModel):
    analysis_id: str
    created_at: str
    filename: str
    media_type: MediaType
    mime_type: str
    file_size_bytes: int
    resolution: str
    quality_assessment: QualityAssessmentResult
    adaptive_decision: AdaptiveRoutingDecision
    detection_result: DeepfakeModelOutput
    forensic_artifacts: ForensicArtifacts = Field(default_factory=ForensicArtifacts)
    processing_time_ms: float
    analysis_limitations: List[str]
    preview_thumbnail_data_url: Optional[str] = None


class HistoryItem(BaseModel):
    analysis_id: str
    created_at: str
    filename: str
    media_type: MediaType
    resolution: str
    file_size_bytes: int
    quality_classification: QualityTier
    composite_quality_score: float
    adaptive_route_name: str
    prediction: PredictionLabel
    confidence: Optional[float] = None
    processing_time_ms: float


class DashboardStats(BaseModel):
    total_analyzed: int
    real_predictions: int
    deepfake_predictions: int
    inconclusive_predictions: int = 0
    unavailable_predictions: int
    quality_distribution: Dict[str, int]
    media_type_distribution: Dict[str, int]
    route_distribution: Dict[str, int]
    average_processing_time_ms: float


class HistoryResponse(BaseModel):
    stats: DashboardStats
    items: List[HistoryItem]


class AsyncJobStatus(BaseModel):
    job_id: str
    upload_id: str
    status: Literal["QUEUED", "RUNNING", "COMPLETED", "FAILED"]
    stage: str
    progress_pct: int = Field(..., ge=0, le=100)
    created_at: str
    updated_at: str
    analysis_id: Optional[str] = None
    error: Optional[str] = None


class DatasetCatalogEntry(BaseModel):
    dataset_id: str
    name: str
    modalities: List[str]
    generators_covered: List[str]
    access_type: Literal["GATED_ACADEMIC", "PUBLIC_TERMS", "COMPETITION_TERMS", "LOCAL_CUSTOM"]
    license_and_terms: str
    official_url: str
    leakage_prevention_policy: str
    local_status: Literal["AVAILABLE_LOCALLY", "NOT_INSTALLED"]
    local_sample_count: int = 0
    splits_available: List[str] = Field(default_factory=list)


class EvaluationRequest(BaseModel):
    dataset_id: str
    split: Literal["test", "val", "train", "all"] = "test"
    max_samples: int = Field(default=40, ge=2, le=500)
    conditions: List[
        Literal[
            "original",
            "medium_resolution",
            "low_resolution",
            "heavy_compression",
            "gaussian_noise",
        ]
    ] = Field(default_factory=lambda: ["original", "low_resolution", "heavy_compression"])
    fusion_strategy: FusionStrategy = "quality_weighted"
    holdout_generator: Optional[str] = None


class ConfusionMatrixData(BaseModel):
    tp: int
    fp: int
    tn: int
    fn: int


class StrategyMetrics(BaseModel):
    strategy_name: str
    samples_evaluated: int
    conclusive_samples: int
    inconclusive_samples: int
    accuracy: Optional[float] = None
    precision: Optional[float] = None
    recall: Optional[float] = None
    f1_score: Optional[float] = None
    roc_auc: Optional[float] = None
    fpr: Optional[float] = None
    fnr: Optional[float] = None
    avg_inference_ms: float
    peak_memory_mb: float
    confusion_matrix: ConfusionMatrixData
    roc_curve: List[Dict[str, float]] = Field(default_factory=list)


class ConditionComparison(BaseModel):
    condition: str
    description: str
    fixed_strategy: StrategyMetrics
    adaptive_strategy: StrategyMetrics
    quality_tier_breakdown: Dict[str, int] = Field(default_factory=dict)


class EvaluationRunReport(BaseModel):
    run_id: str
    created_at: str
    dataset_id: str
    dataset_name: str
    split: str
    holdout_generator: Optional[str] = None
    fusion_strategy: FusionStrategy
    total_base_samples: int
    models_used: List[str]
    conditions: List[ConditionComparison]
    summary_notes: List[str]


class HealthResponse(BaseModel):
    status: Literal["ok"]
    service: str
    version: str
    runtime: Dict[str, Any]
    model: ModelInfo
    models_registry: List[ModelInfo] = Field(default_factory=list)
    quality_thresholds: Dict[str, Any]
