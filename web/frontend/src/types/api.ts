/**
 * PulseVision API TypeScript Definitions
 * Reflects exact FastAPI backend contracts from web/backend/
 */

export interface HealthResponse {
  status: string;
  model_available: boolean;
  model_path: string | null;
  project_root: string;
}

export interface UploadResponse {
  job_id: string;
  filename: string;
  size_bytes: number;
  ground_truth_filename?: string | null;
}

export interface UploadProgressInfo {
  percent: number;
  loadedBytes: number;
  totalBytes: number;
  speedBytesPerSec: number;
  estimatedRemainingSec: number;
  isComplete: boolean;
}

export interface AnalyzeResponse {
  job_id: string;
  status: string;
}

export type JobStatusType = 'queued' | 'processing' | 'completed' | 'failed' | 'cancelled';

export interface LogEntry {
  timestamp: string;
  message: string;
  level: 'info' | 'warning' | 'error';
}

export interface JobStatusResponse {
  job_id: string;
  status: JobStatusType;
  stage: string;
  stage_number: number;
  total_stages: number;
  progress: number;
  frames_processed: number;
  total_frames: number;
  elapsed_seconds: number;
  video_filename: string;
  error: string | null;
  logs: LogEntry[];
}

export interface SampleFrameItem {
  filename: string;
  frame_index: number;
  timestamp_sec: number;
  subdir: string;
}

export interface VideoInfo {
  fps: number;
  total_frames: number;
  width: number;
  height: number;
  duration_sec: number;
  sample_frames?: SampleFrameItem[];
}

export interface ModelInfo {
  parameters: number;
  epoch: number | string;
  framework: string;
  architecture: string;
  checkpoint: string;
}

export interface MetricsInfo {
  mae: number;
  rmse: number;
  pearson: number;
  mean_error: number;
  max_error: number;
  gt_format?: string;
}

export interface SignalData {
  raw: number[][];
  wavelet: number[][];
  fps?: number;
  sample_duration_sec?: number;
}

export interface QualityCheck {
  id: string;
  name: string;
  passed: boolean;
  value: string;
  threshold: string;
  detail: string;
  status: 'pass' | 'warning' | 'fail';
}

export interface MotionMetrics {
  eye_distance_mean_px: number;
  eye_distance_std_px: number;
  eye_angle_mean_deg: number;
  eye_angle_std_deg: number;
}

export interface QualityAssessment {
  overall_quality: 'Optimal' | 'Acceptable' | 'Degraded' | 'Insufficient';
  optical_quality?: 'Optimal' | 'Acceptable' | 'Degraded' | 'Insufficient';
  is_model_collapsed?: boolean;
  checks: QualityCheck[];
  warnings: string[];
  motion_metrics: MotionMetrics;
}

export interface FrequencyAnalysis {
  frequencies_hz: number[];
  power_spectrum: number[];
  dominant_frequency_hz: number;
  dominant_frequency_bpm: number;
  snr_db: number;
  cardiac_band_hz: [number, number];
  cardiac_band_bpm: [number, number];
  has_ambiguous_peaks: boolean;
  secondary_peak_bpm: number | null;
  model_spectral_diff_bpm: number;
}

export interface AttentionInfo {
  type: string;
  input_dim: number;
  seq_len: number;
  weights: number[][];
  has_spatial_attention: boolean;
  architecture_explanation: string;
}

export interface IntermediateArtifacts {
  face_detection?: string;
  face_landmarks?: string;
  face_alignment?: string;
  roi_visualization?: string;
  stmap_combined?: string;
  prediction_chart?: string;
  signal_comparison?: string;
  frequency_spectrum?: string;
}

export interface ExplainabilityInfo {
  video_summary: string;
  stages_completed: string;
  signal_extraction_method: string;
  denoising_method: string;
  heart_rate_determination: string;
  attention_behavior: string;
  disclaimer: string;
}

export interface PredictionStats {
  mean_bpm: number;
  std_bpm: number;
  variance: number;
  min_bpm: number;
  max_bpm: number;
}

export interface ModelHealthInfo {
  is_collapsed: boolean;
  status: 'healthy' | 'unreliable';
  prediction_variance: number;
  prediction_std_bpm: number;
  min_bpm: number;
  max_bpm: number;
  mean_bpm: number;
  diagnosis: string;
}

export interface NeuralEstimate {
  bpm: number;
  window_predictions: number[];
  std: number;
  variance: number;
  min_bpm: number;
  max_bpm: number;
  is_reliable: boolean;
  status: 'healthy' | 'unreliable';
  checkpoint: string;
  epoch: number | string;
  diagnosis: string;
}

export interface SpectralEstimate {
  bpm: number;
  method: string;
  snr_db: number;
  window_snr_db: number;
  dominant_hz: number;
  peak_stability_std: number;
  valid_window_fraction: number;
  is_boundary_peak: boolean;
  has_ambiguous_peaks: boolean;
  is_reliable: boolean;
  status: 'optimal' | 'acceptable' | 'degraded' | 'insufficient';
}

export interface PipelineQuality {
  neural_status: 'healthy' | 'unreliable';
  optical_status: 'optimal' | 'acceptable' | 'degraded' | 'insufficient';
  spectral_status: 'optimal' | 'acceptable' | 'degraded' | 'insufficient';
  overall_status: 'optimal' | 'acceptable' | 'degraded' | 'insufficient' | 'partial';
  estimation_status?: string;
  face_continuity_percent: number;
  snr_global_db: number;
  snr_window_db: number;
  summary: string;
}

export interface SelectedEstimate {
  bpm: number | null;
  estimator: 'neural' | 'spectral' | 'concordant' | 'none';
  rationale: string;
}

export interface PipelineResult {
  neural?: NeuralEstimate;
  spectral?: SpectralEstimate;
  quality?: PipelineQuality;
  selected?: SelectedEstimate;
  estimated_bpm: number;
  selected_bpm?: number | null;
  selected_estimator?: 'neural' | 'spectral' | 'concordant' | 'none';
  selection_rationale?: string;
  neural_bpm: number;
  spectral_bpm: number;
  neural_model_status?: 'healthy' | 'unreliable';
  spectral_quality_status?: 'optimal' | 'acceptable' | 'degraded' | 'insufficient';
  bpm_difference?: number;
  primary_bpm_source?: string;
  method_comparison?: {
    methods: Record<string, any>;
    selected_method: string;
    rationale: string;
  };
  sliding_window_spectral?: {
    median_bpm: number;
    mean_bpm: number;
    std_bpm: number;
    mean_snr_db: number;
    overall_quality: string;
    window_count: number;
    timeline: Array<{
      window_index: number;
      start_sec: number;
      end_sec: number;
      bpm: number;
      snr_db: number;
      quality: string;
      prominence: number;
      is_boundary: boolean;
    }>;
  };
  predictions_per_window: number[];
  predictions_unrounded?: number[];
  prediction_stats?: PredictionStats;
  model_health?: ModelHealthInfo;
  num_windows: number;
  total_frames_processed: number;
  faces_detected: number;
  faces_failed: number;
  stmaps_generated: number;
  processing_time_sec: number;
  model_info: ModelInfo;
  ground_truth: number[] | null;
  metrics: MetricsInfo | null;
  has_ground_truth: boolean;
  signal_data: SignalData;
  attention_weights: number[][];
  attention_info?: AttentionInfo;
  frequency_analysis?: FrequencyAnalysis | null;
  quality_assessment?: QualityAssessment;
  intermediate_artifacts?: IntermediateArtifacts;
  explainability?: ExplainabilityInfo;
}

export interface FullResultResponse {
  status: 'completed' | 'processing' | 'failed';
  job_id: string;
  video_info?: VideoInfo;
  result?: PipelineResult;
  elapsed_seconds: number;
  logs?: LogEntry[];
  error?: string;
  message?: string;
}

export interface OutputFileItem {
  path: string;
  size_bytes: number;
  subdir: string;
  name: string;
}

export interface OutputFilesResponse {
  files: OutputFileItem[];
}

export interface DeleteJobResponse {
  message: string;
  job_id: string;
}

export interface CleanupResponse {
  message: string;
  deleted_jobs: string[];
  count: number;
}
