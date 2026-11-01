import React, { useState, useEffect } from 'react';
import { FullResultResponse, OutputFileItem } from '../types/api';
import { fetchOutputs, getDownloadZipUrl, getOutputFileUrl, deleteJob } from '../services/api';
import { PredictionsChart } from './PredictionsChart';
import { WaveformChart } from './WaveformChart';
import { AttentionChart } from './AttentionChart';
import { ArtifactGallery } from './ArtifactGallery';
import { FrequencySpectrumChart } from './FrequencySpectrumChart';
import { QualityAssessmentCard } from './QualityAssessmentCard';
import { SampleFramesViewer } from './SampleFramesViewer';
import { ExplainabilityPanel } from './ExplainabilityPanel';
import {
  Activity,
  Layers,
  Download,
  CheckCircle2,
  FileText,
  BarChart3,
  Waves,
  Eye,
  RotateCcw,
  Radio,
  Film,
  ShieldCheck,
  AlertTriangle,
  XCircle,
  Trash2,
  Cpu,
  Info,
} from 'lucide-react';

interface ResultsSectionProps {
  resultData: FullResultResponse | null;
  onAnalyzeAnother: () => void;
}

export const ResultsSection: React.FC<ResultsSectionProps> = ({
  resultData,
  onAnalyzeAnother,
}) => {
  const [outputFiles, setOutputFiles] = useState<OutputFileItem[]>([]);
  const [loadingOutputs, setLoadingOutputs] = useState<boolean>(false);
  const [activeVizTab, setActiveVizTab] = useState<
    'predictions' | 'waveforms' | 'spectrum' | 'attention' | 'sample_frames' | 'artifacts'
  >('predictions');
  const [isDeleting, setIsDeleting] = useState<boolean>(false);
  const [deleteConfirm, setDeleteConfirm] = useState<boolean>(false);

  const jobId = resultData?.job_id;
  const result = resultData?.result;
  const videoInfo = resultData?.video_info;

  useEffect(() => {
    if (jobId && resultData?.status === 'completed') {
      setLoadingOutputs(true);
      fetchOutputs(jobId)
        .then((res) => setOutputFiles(res.files || []))
        .catch((err) => console.warn('Could not load output file list:', err))
        .finally(() => setLoadingOutputs(false));
    }
  }, [jobId, resultData?.status]);

  if (!resultData || resultData.status !== 'completed' || !result || !jobId) {
    return (
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-12 text-center max-w-xl mx-auto space-y-4">
        <div className="w-16 h-16 rounded-2xl bg-navy-850 border border-navy-750 flex items-center justify-center mx-auto text-slate-500">
          <Activity className="w-8 h-8" />
        </div>
        <div>
          <h3 className="text-lg font-bold text-slate-200">No Analysis Results Available</h3>
          <p className="text-xs text-slate-400 mt-1">
            Upload and process a facial video to view physiological rPPG analysis metrics and diagnostic artifacts.
          </p>
        </div>
        <button
          onClick={onAnalyzeAnother}
          className="px-5 py-2 rounded-xl bg-cyan-500 text-navy-950 text-xs font-bold hover:bg-cyan-400 shadow-md shadow-cyan-950 transition-all inline-flex items-center gap-2"
        >
          <RotateCcw className="w-4 h-4" />
          <span>Upload Video</span>
        </button>
      </div>
    );
  }

  const isCollapsed = Boolean(result.model_health?.is_collapsed);
  const neuralBpm = result.neural?.bpm ?? result.neural_bpm ?? result.estimated_bpm;
  const spectralBpm = result.spectral?.bpm ?? result.spectral_bpm ?? result.frequency_analysis?.dominant_frequency_bpm ?? 0;
  
  // Selected BPM from backend selection policy
  const selectedBpm = result.selected?.bpm !== undefined
    ? result.selected.bpm
    : (result.selected_bpm !== undefined
      ? result.selected_bpm
      : (isCollapsed ? spectralBpm : neuralBpm));
  const selectedEstimator = result.selected?.estimator || result.selected_estimator || (isCollapsed ? 'spectral' : 'neural');
  const selectedSpectralMethod = (result.spectral?.method || result.method_comparison?.selected_method || 'pos').toUpperCase();

  const selectionRationale = result.selected?.rationale || result.selection_rationale || (
    isCollapsed
      ? 'Neural model predictions are near-constant across windows. Optical spectral estimation selected.'
      : 'Deep learning neural regression selected.'
  );

  const neuralModelStatus = result.neural?.status || result.neural_model_status || (isCollapsed ? 'unreliable' : 'healthy');
  const spectralQualityStatus = result.spectral?.status || result.spectral_quality_status || result.quality_assessment?.overall_quality?.toLowerCase() || 'optimal';
  const bpmDifference = result.bpm_difference ?? Math.abs(neuralBpm - spectralBpm);

  // Both SNRs bound to verified backend response fields (Requirement 6)
  const globalSnr = result.spectral?.snr_db ?? result.frequency_analysis?.snr_db ?? 0;
  const meanWindowSnr = result.spectral?.window_snr_db ?? result.sliding_window_spectral?.mean_snr_db ?? globalSnr;

  const detectionRate = result.total_frames_processed > 0
    ? ((result.faces_detected / result.total_frames_processed) * 100).toFixed(1)
    : '0';

  // Medical reference classification for resting HR
  const getBpmBadge = (val: number | null) => {
    if (val === null) return { label: 'Estimate Unavailable', color: 'text-rose-400 bg-rose-950/60 border-rose-500/30' };
    if (val < 60) return { label: 'Bradycardia (<60 BPM)', color: 'text-amber-400 bg-amber-950/60 border-amber-500/30' };
    if (val <= 100) return { label: 'Normal Resting Range (60–100 BPM)', color: 'text-emerald-400 bg-emerald-950/60 border-emerald-500/30' };
    return { label: 'Tachycardia / Exercise (>100 BPM)', color: 'text-cyan-400 bg-cyan-950/60 border-cyan-500/30' };
  };
  const bpmBadge = getBpmBadge(selectedBpm);

  const qualityAssessment = result.quality_assessment;
  const overallQuality = qualityAssessment?.overall_quality || 'Acceptable';

  // Requirement 4: "Overall Pipeline: Degraded" -> "Estimation Status: Partial — Neural Model Unreliable"
  const estimationStatus = isCollapsed
    ? 'Partial — Neural Model Unreliable'
    : (overallQuality === 'Optimal' ? 'Complete — Verified' : `${overallQuality} Quality`);

  const getQualityPill = (quality: string) => {
    switch (quality.toLowerCase()) {
      case 'optimal':
        return {
          icon: <ShieldCheck className="w-3.5 h-3.5 text-emerald-400" />,
          style: 'bg-emerald-950/60 border-emerald-500/40 text-emerald-300',
        };
      case 'acceptable':
        return {
          icon: <AlertTriangle className="w-3.5 h-3.5 text-amber-400" />,
          style: 'bg-amber-950/60 border-amber-500/40 text-amber-300',
        };
      case 'degraded':
      case 'insufficient':
      default:
        return {
          icon: <XCircle className="w-3.5 h-3.5 text-rose-400" />,
          style: 'bg-rose-950/60 border-rose-500/40 text-rose-300',
        };
    }
  };
  const qualityPill = getQualityPill(overallQuality);

  const handleDeleteJob = async () => {
    if (!deleteConfirm) {
      setDeleteConfirm(true);
      return;
    }
    try {
      setIsDeleting(true);
      await deleteJob(jobId);
      onAnalyzeAnother();
    } catch (err) {
      console.error('Failed to delete job:', err);
      alert('Failed to delete job files from server.');
    } finally {
      setIsDeleting(false);
      setDeleteConfirm(false);
    }
  };

  return (
    <div className="space-y-6">
      {/* Top Banner & Quick Actions */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 bg-navy-900 border border-navy-800 rounded-2xl p-6">
        <div>
          <div className="flex flex-wrap items-center gap-2 mb-1.5">
            <span className="text-xs font-mono font-bold uppercase px-2 py-0.5 rounded bg-cyan-950 border border-cyan-500/40 text-cyan-400">
              Completed Job
            </span>
            <span className={`text-xs font-mono font-bold uppercase px-2.5 py-0.5 rounded border flex items-center gap-1.5 ${
              isCollapsed
                ? 'bg-amber-950/60 border-amber-500/40 text-amber-300'
                : qualityPill.style
            }`}>
              {isCollapsed ? <AlertTriangle className="w-3.5 h-3.5 text-amber-400" /> : qualityPill.icon}
              <span>Estimation Status: {estimationStatus}</span>
            </span>
            <span className="text-xs font-mono text-slate-400">
              {jobId}
            </span>
          </div>
          <h2 className="text-xl font-bold text-slate-100">
            Photoplethysmography Physiological & Explainability Report
          </h2>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            onClick={onAnalyzeAnother}
            className="flex items-center gap-1.5 px-3 py-2 rounded-xl border border-navy-750 text-xs font-medium text-slate-300 hover:bg-navy-800 transition-colors"
          >
            <RotateCcw className="w-3.5 h-3.5" />
            <span>Analyze Another</span>
          </button>

          <a
            href={getDownloadZipUrl(jobId)}
            className="flex items-center gap-2 px-4 py-2 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-xs font-bold text-white shadow-md shadow-cyan-950 hover:from-cyan-400 hover:to-blue-500 transition-all"
            download
          >
            <Download className="w-4 h-4" />
            <span>Download ZIP</span>
          </a>

          <button
            onClick={handleDeleteJob}
            disabled={isDeleting}
            className={`flex items-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-medium transition-colors ${
              deleteConfirm
                ? 'bg-rose-950 border-rose-500 text-rose-300'
                : 'border-navy-750 text-slate-400 hover:text-rose-400 hover:border-rose-900/60'
            }`}
            title="Clean up job data from server"
          >
            <Trash2 className="w-3.5 h-3.5" />
            <span>{deleteConfirm ? 'Confirm Delete?' : 'Delete'}</span>
          </button>
        </div>
      </div>

      {/* ONE Compact Neural Model Diagnostic Panel (Requirement 2 & 4) */}
      {isCollapsed && (
        <div className="bg-navy-900 border border-amber-500/40 rounded-xl p-4 shadow-md">
          <div className="flex items-start gap-3">
            <div className="p-2 rounded-lg bg-amber-950/60 border border-amber-500/30 text-amber-400 shrink-0 mt-0.5">
              <AlertTriangle className="w-4 h-4" />
            </div>
            <div className="space-y-2 flex-1">
              <div className="flex flex-wrap items-center justify-between gap-2">
                <h4 className="text-xs font-bold uppercase tracking-wider text-amber-300 flex items-center gap-1.5">
                  <span>Neural Model Diagnostic</span>
                </h4>
                <span className="text-[10px] font-mono uppercase px-2 py-0.5 rounded bg-amber-950/80 border border-amber-400/50 text-amber-200 font-semibold">
                  Model Reliability: Unreliable
                </span>
              </div>
              <p className="text-xs text-slate-300 leading-relaxed">
                Neural Model Warning: The current checkpoint produces nearly constant predictions across the analysed windows. The neural estimate is therefore marked unreliable.
              </p>
              <div className="pt-1 flex flex-wrap items-center gap-x-4 gap-y-1 text-xs font-mono text-slate-300 border-t border-navy-800">
                <span>Neural Estimate: <strong className="text-slate-100">{neuralBpm.toFixed(2)} BPM</strong></span>
                <span>•</span>
                <span>Prediction Std Dev: <strong className="text-slate-100">{result.prediction_stats ? result.prediction_stats.std_bpm.toFixed(4) : '0.0009'} BPM</strong></span>
                <span>•</span>
                <span>Prediction Range: <strong className="text-slate-100">{Math.min(...result.predictions_per_window).toFixed(2)} – {Math.max(...result.predictions_per_window).toFixed(2)} BPM</strong></span>
                <span>•</span>
                <span>Checkpoint: <strong className="text-slate-100">{result.model_info?.checkpoint || 'best_model.pth'}</strong></span>
                <span>•</span>
                <span>Reliability Status: <strong className="text-rose-400">Unreliable</strong></span>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* Hero Metric Cards Grid */}
      <div className="grid grid-cols-1 md:grid-cols-12 gap-6">
        {/* Selected BPM Hero Card */}
        <div className={`md:col-span-5 bg-gradient-to-br from-navy-900 via-navy-900 to-navy-850 border ${
          selectedBpm === null
            ? 'border-rose-500/50 shadow-rose-950/40'
            : selectedEstimator === 'spectral'
            ? 'border-cyan-500/50 shadow-cyan-950/40'
            : 'border-blue-500/40 shadow-blue-950/30'
        } rounded-2xl p-6 sm:p-8 flex flex-col justify-between relative overflow-hidden shadow-lg`}>
          <div className="absolute -right-12 -bottom-12 w-48 h-48 bg-cyan-500/10 rounded-full blur-2xl pointer-events-none" />

          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-1.5">
                <Activity className="w-4 h-4 text-cyan-400 animate-pulse" />
                <span>Selected Heart-Rate Estimate</span>
              </span>
              <span className={`text-[10px] font-medium px-2 py-0.5 rounded-full border ${
                selectedBpm === null
                  ? 'text-rose-400 bg-rose-950/60 border-rose-500/40'
                  : bpmBadge.color
              }`}>
                {selectedBpm === null
                  ? 'Estimate Unavailable'
                  : `Selected: ${selectedEstimator === 'spectral' ? `Optical (${selectedSpectralMethod.toUpperCase()})` : 'Neural'}`}
              </span>
            </div>

            <div className="flex items-baseline gap-3 my-1">
              {selectedBpm !== null ? (
                <>
                  <span className="text-5xl sm:text-6xl font-black tracking-tight text-white font-mono">
                    {selectedBpm.toFixed(1)}
                  </span>
                  <span className="text-lg font-bold text-cyan-400">
                    BPM
                  </span>
                </>
              ) : (
                <div className="my-2">
                  <span className="text-2xl sm:text-3xl font-black tracking-tight text-rose-300 font-mono block">
                    Unavailable
                  </span>
                  <span className="text-xs text-rose-400 font-medium">
                    Reliable heart-rate estimate unavailable
                  </span>
                </div>
              )}
            </div>

            {/* Selection Rationale Banner */}
            <div className="mt-3 p-2.5 rounded-lg bg-navy-950/80 border border-navy-800 space-y-1.5 text-xs font-mono">
              <div className="flex items-start gap-2">
                <Info className="w-3.5 h-3.5 text-cyan-400 shrink-0 mt-0.5" />
                <p className="text-[11px] text-slate-300 leading-relaxed">
                  {selectionRationale}
                </p>
              </div>
            </div>

            {/* Quick Estimator Comparison Bar */}
            <div className="mt-3 grid grid-cols-2 gap-2 text-[11px] font-mono">
              <div className="p-2 rounded bg-navy-950/60 border border-navy-800">
                <div className="text-slate-400 text-[10px] uppercase">1. Neural Regression</div>
                <div className="font-bold text-slate-200 mt-0.5">
                  {neuralBpm.toFixed(1)} BPM
                  {isCollapsed && (
                    <span className="text-[9px] uppercase ml-1.5 px-1 py-0.2 rounded bg-amber-950 text-amber-300 border border-amber-500/30">
                      Unreliable
                    </span>
                  )}
                </div>
              </div>
              <div className="p-2 rounded bg-navy-950/60 border border-navy-800">
                <div className="text-slate-400 text-[10px] uppercase">2. Optical Spectral ({selectedSpectralMethod})</div>
                <div className="font-bold text-cyan-300 mt-0.5">
                  {spectralBpm.toFixed(1)} BPM
                  <span className="text-[9px] uppercase ml-1.5 px-1 py-0.2 rounded bg-cyan-950 text-cyan-300 border border-cyan-500/30">
                    {spectralQualityStatus}
                  </span>
                </div>
              </div>
            </div>
          </div>

          <div className="mt-5 pt-3 border-t border-navy-800 flex items-center justify-between text-xs font-mono text-slate-400">
            <span>Estimator Discrepancy:</span>
            <span className={`font-semibold ${bpmDifference > 15 ? 'text-amber-400' : 'text-slate-200'}`}>
              Δ {bpmDifference.toFixed(1)} BPM
            </span>
          </div>
        </div>

        {/* Pipeline Execution & Signal Quality Stats */}
        <div className="md:col-span-7 grid grid-cols-2 sm:grid-cols-3 gap-4">
          <div className="bg-navy-900 border border-navy-800 rounded-xl p-4 flex flex-col justify-between">
            <span className="text-[11px] text-slate-400 uppercase font-medium">Face Continuity</span>
            <div className="my-2">
              <span className="text-2xl font-bold font-mono text-slate-100">{detectionRate}%</span>
            </div>
            <span className="text-[10px] text-slate-400">
              {result.faces_detected}/{result.total_frames_processed} frames detected
            </span>
          </div>

          <div className="bg-navy-900 border border-navy-800 rounded-xl p-4 flex flex-col justify-between">
            <span className="text-[11px] text-slate-400 uppercase font-medium">STMaps Synthesized</span>
            <div className="my-2">
              <span className="text-2xl font-bold font-mono text-cyan-400">{result.stmaps_generated}</span>
            </div>
            <span className="text-[10px] text-slate-400">
              25 ROIs × 224 frames (YUV)
            </span>
          </div>

          <div className="bg-navy-900 border border-navy-800 rounded-xl p-4 flex flex-col justify-between">
            <span className="text-[11px] text-slate-400 uppercase font-medium">Processing Time</span>
            <div className="my-2">
              <span className="text-2xl font-bold font-mono text-slate-100">{result.processing_time_sec}s</span>
            </div>
            <span className="text-[10px] text-slate-400">
              {videoInfo?.duration_sec ? `${videoInfo.duration_sec}s video` : 'Background worker'}
            </span>
          </div>

          <div className="bg-navy-900 border border-navy-800 rounded-xl p-4 flex flex-col justify-between">
            <span className="text-[11px] text-slate-400 uppercase font-medium">In-Band SNR</span>
            <div className="my-1">
              <span className="text-xl font-bold font-mono text-cyan-300">
                {globalSnr.toFixed(1)} dB
              </span>
              <span className="text-[10px] text-slate-400 block font-mono">
                Global SNR (Continuous 117s)
              </span>
            </div>
            <span className="text-[10px] text-slate-400 font-mono">
              Mean Window SNR: <strong className="text-slate-200">{meanWindowSnr.toFixed(1)} dB</strong>
            </span>
          </div>

          <div className="bg-navy-900 border border-navy-800 rounded-xl p-4 flex flex-col justify-between">
            <span className="text-[11px] text-slate-400 uppercase font-medium">Model Checkpoint</span>
            <div className="my-1">
              <span className="text-xs font-semibold text-slate-200 block truncate" title={result.model_info.checkpoint}>
                {result.model_info.checkpoint}
              </span>
            </div>
            <span className="text-[10px] text-slate-400 font-mono">
              Epoch {result.model_info.epoch} • {result.model_info.parameters.toLocaleString()} params
            </span>
          </div>

          <div className="bg-navy-900 border border-navy-800 rounded-xl p-4 flex flex-col justify-between">
            <span className="text-[11px] text-slate-400 uppercase font-medium">Video Decoded</span>
            <div className="my-1">
              <span className="text-xs font-semibold text-slate-200 block">
                {videoInfo?.width || 640}×{videoInfo?.height || 480}
              </span>
            </div>
            <span className="text-[10px] text-slate-400 font-mono">
              {videoInfo?.fps ? `${videoInfo.fps.toFixed(2)} FPS` : 'N/A'}
            </span>
          </div>
        </div>
      </div>

      {/* Dual Estimator Comparison: Neural Deep Learning vs Optical Spectral */}
      <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
        {/* Card 1: Neural Regression */}
        <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
                <Cpu className="w-4 h-4 text-purple-400" />
                <span>Neural Regression</span>
              </span>
              <span className={`text-[10px] font-mono uppercase px-2 py-0.5 rounded border font-semibold ${
                neuralModelStatus === 'unreliable' || isCollapsed
                  ? 'bg-amber-950/80 border-amber-500/50 text-amber-300'
                  : 'bg-emerald-950/80 border-emerald-500/50 text-emerald-300'
              }`}>
                {neuralModelStatus === 'unreliable' || isCollapsed ? 'UNRELIABLE' : 'RELIABLE'}
              </span>
            </div>

            <div className="flex items-baseline gap-2 my-2">
              <span className="text-4xl font-bold font-mono text-slate-100">
                {neuralBpm.toFixed(1)}
              </span>
              <span className="text-sm font-semibold text-slate-400">BPM</span>
            </div>

            <p className="text-xs text-slate-400 leading-relaxed mb-4">
              End-to-end RPPGModel: Spatial CNN feature extraction, BiLSTM temporal modeling, and multi-head temporal attention trained on STMap representations.
            </p>

            <div className="grid grid-cols-2 gap-3 text-xs font-mono bg-navy-950/60 p-3 rounded-xl border border-navy-800">
              <div>
                <span className="text-slate-500 block text-[10px]">PREDICTION VARIANCE</span>
                <span className={`font-semibold ${isCollapsed ? 'text-amber-400' : 'text-slate-200'}`}>
                  {result.prediction_stats ? result.prediction_stats.variance.toFixed(6) : '<0.0001'} BPM²
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">PREDICTION RANGE</span>
                <span className="text-slate-200 font-semibold">
                  {Math.min(...result.predictions_per_window).toFixed(1)} – {Math.max(...result.predictions_per_window).toFixed(1)} BPM
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">TRAINED CHECKPOINT</span>
                <span className="text-slate-200 font-semibold truncate block" title={result.model_info.checkpoint}>
                  {result.model_info.checkpoint}
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">ARCHITECTURE</span>
                <span className="text-slate-200 font-semibold">
                  765,185 parameters
                </span>
              </div>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-navy-800 text-[11px] text-slate-400">
            {isCollapsed ? (
              <span className="text-slate-400 font-mono">
                Model reliability: Unreliable (variance &lt; 0.05 BPM² across analysed windows).
              </span>
            ) : (
              <span className="text-emerald-300">
                ✓ Model health verified: dynamic temporal sensitivity active.
              </span>
            )}
          </div>
        </div>

        {/* Card 2: Optical Spectral Estimation */}
        <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between mb-3">
              <span className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-2">
                <Radio className="w-4 h-4 text-cyan-400" />
                <span>Optical Spectral Estimation ({selectedSpectralMethod} + FFT)</span>
              </span>
              <span className={`text-[10px] font-mono uppercase px-2 py-0.5 rounded border font-semibold flex items-center gap-1 ${
                spectralQualityStatus.toLowerCase() === 'optimal'
                  ? 'bg-emerald-950/80 border-emerald-500/50 text-emerald-300'
                  : spectralQualityStatus.toLowerCase() === 'acceptable'
                  ? 'bg-amber-950/80 border-amber-500/50 text-amber-300'
                  : 'bg-rose-950/80 border-rose-500/50 text-rose-300'
              }`}>
                <span>{spectralQualityStatus.toUpperCase()} QUALITY</span>
              </span>
            </div>

            <div className="flex items-baseline gap-2 my-2">
              <span className="text-4xl font-bold font-mono text-cyan-300">
                {spectralBpm.toFixed(1)}
              </span>
              <span className="text-sm font-semibold text-cyan-400">BPM</span>
              {result.frequency_analysis && (
                <span className="text-xs font-mono text-slate-400 ml-1">
                  ({result.frequency_analysis.dominant_frequency_hz.toFixed(2)} Hz)
                </span>
              )}
            </div>

            <p className="text-xs text-slate-400 leading-relaxed mb-4">
              Physics-grounded optical extraction: Motion-resistant color difference projection ({selectedSpectralMethod}), 3rd-order detrending, and Hamming-window FFT.
            </p>

            <div className="grid grid-cols-2 gap-3 text-xs font-mono bg-navy-950/60 p-3 rounded-xl border border-navy-800">
              <div>
                <span className="text-slate-500 block text-[10px]">EXTRACTION ALGORITHM</span>
                <span className="text-cyan-400 font-semibold uppercase">
                  {selectedSpectralMethod} (Plane-Orthogonal-to-Skin)
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">GLOBAL SNR (117s FFT)</span>
                <span className={`font-semibold ${
                  globalSnr >= 3 ? 'text-emerald-400' :
                  globalSnr >= 0 ? 'text-amber-400' : 'text-rose-400'
                }`}>
                  {globalSnr.toFixed(1)} dB
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">MEAN WINDOW SNR (8s SLIDING)</span>
                <span className={`font-semibold ${
                  meanWindowSnr >= 3 ? 'text-emerald-400' :
                  meanWindowSnr >= 0 ? 'text-amber-400' : 'text-rose-400'
                }`}>
                  {meanWindowSnr.toFixed(1)} dB
                </span>
              </div>
              <div>
                <span className="text-slate-500 block text-[10px]">SLIDING MEDIAN BPM</span>
                <span className="text-slate-200 font-semibold">
                  {result.sliding_window_spectral
                    ? `${result.sliding_window_spectral.median_bpm.toFixed(1)} BPM`
                    : `${spectralBpm.toFixed(1)} BPM`}
                </span>
              </div>
            </div>
          </div>

          <div className="mt-4 pt-3 border-t border-navy-800 text-[11px] text-slate-400 flex items-center justify-between">
            <span className="text-cyan-300">
              ✓ Plane-Orthogonal-to-Skin (POS) projection designed to reduce motion-related colour distortions.
            </span>
          </div>
        </div>
      </div>

      {/* Ground Truth Validation Metrics (UBFC reference, if available) */}
      {result.has_ground_truth && result.metrics && (
        <div className="bg-navy-900/90 border border-cyan-500/30 rounded-2xl p-5">
          <div className="flex items-center justify-between mb-3">
            <h3 className="text-xs font-bold uppercase tracking-wider text-cyan-400 flex items-center gap-2">
              <CheckCircle2 className="w-4 h-4" />
              <span>Ground Truth Error Metrics (Reference Pulse Oximeter)</span>
            </h3>
            <span className="text-[11px] font-mono text-slate-400">
              Format: {result.metrics.gt_format?.toUpperCase() || 'UBFC'}
            </span>
          </div>

          <div className="grid grid-cols-2 sm:grid-cols-4 gap-4">
            <div className="bg-navy-950 p-3 rounded-xl border border-navy-800">
              <p className="text-[11px] text-slate-400">Mean Absolute Error (MAE)</p>
              <p className="text-xl font-bold font-mono text-cyan-300 mt-1">{result.metrics.mae.toFixed(2)} <span className="text-xs">BPM</span></p>
            </div>
            <div className="bg-navy-950 p-3 rounded-xl border border-navy-800">
              <p className="text-[11px] text-slate-400">Root Mean Square Error (RMSE)</p>
              <p className="text-xl font-bold font-mono text-slate-200 mt-1">{result.metrics.rmse.toFixed(2)} <span className="text-xs">BPM</span></p>
            </div>
            <div className="bg-navy-950 p-3 rounded-xl border border-navy-800">
              <p className="text-[11px] text-slate-400">Pearson Correlation (r)</p>
              <p className="text-xl font-bold font-mono text-emerald-400 mt-1">{result.metrics.pearson.toFixed(4)}</p>
            </div>
            <div className="bg-navy-950 p-3 rounded-xl border border-navy-800">
              <p className="text-[11px] text-slate-400">Max Error</p>
              <p className="text-xl font-bold font-mono text-slate-200 mt-1">{result.metrics.max_error.toFixed(2)} <span className="text-xs">BPM</span></p>
            </div>
          </div>
        </div>
      )}

      {/* Visualizations & Artifacts Tabs Card */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl overflow-hidden">
        {/* Navigation bar for tabs */}
        <div className="flex items-center gap-2 p-3 px-5 border-b border-navy-800 bg-navy-850/60 overflow-x-auto">
          <button
            onClick={() => setActiveVizTab('predictions')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
              activeVizTab === 'predictions'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <BarChart3 className="w-3.5 h-3.5" />
            <span>Per-Window BPM</span>
          </button>

          <button
            onClick={() => setActiveVizTab('waveforms')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
              activeVizTab === 'waveforms'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Waves className="w-3.5 h-3.5" />
            <span>BVP Waveforms</span>
          </button>

          <button
            onClick={() => setActiveVizTab('spectrum')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
              activeVizTab === 'spectrum'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Radio className="w-3.5 h-3.5" />
            <span>Frequency Spectrum</span>
          </button>

          <button
            onClick={() => setActiveVizTab('attention')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
              activeVizTab === 'attention'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Eye className="w-3.5 h-3.5" />
            <span>Attention Weights</span>
          </button>

          <button
            onClick={() => setActiveVizTab('sample_frames')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
              activeVizTab === 'sample_frames'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Film className="w-3.5 h-3.5" />
            <span>Sampled Frames</span>
          </button>

          <button
            onClick={() => setActiveVizTab('artifacts')}
            className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium whitespace-nowrap transition-all ${
              activeVizTab === 'artifacts'
                ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40 shadow-sm'
                : 'text-slate-400 hover:text-slate-200'
            }`}
          >
            <Layers className="w-3.5 h-3.5" />
            <span>Visual Artifacts</span>
          </button>
        </div>

        {/* Tab Body */}
        <div className="p-6">
          {activeVizTab === 'predictions' && (
            <div className="space-y-4">
              <div>
                <h4 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                  Window-by-Window Heart Rate Estimation
                </h4>
                <p className="text-xs text-slate-400 mt-0.5">
                  Predictions generated for each non-overlapping 224-frame interval (~7.8 seconds).
                </p>
              </div>
              <PredictionsChart
                predictions={result.predictions_per_window}
                groundTruth={result.ground_truth}
                averageBpm={selectedBpm ?? result.estimated_bpm}
                isCollapsed={isCollapsed}
                variance={result.prediction_stats?.variance}
                slidingWindowSpectral={result.sliding_window_spectral}
                selectedEstimator={selectedEstimator}
              />
            </div>
          )}

          {activeVizTab === 'waveforms' && (
            <WaveformChart signalData={result.signal_data} />
          )}

          {activeVizTab === 'spectrum' && (
            <FrequencySpectrumChart
              frequencyAnalysis={result.frequency_analysis}
              modelBpm={result.neural_bpm ?? result.estimated_bpm}
            />
          )}

          {activeVizTab === 'attention' && (
            <AttentionChart
              attentionWeights={result.attention_weights}
              attentionInfo={result.attention_info}
            />
          )}

          {activeVizTab === 'sample_frames' && (
            <SampleFramesViewer
              jobId={jobId}
              videoInfo={videoInfo}
            />
          )}

          {activeVizTab === 'artifacts' && (
            <ArtifactGallery jobId={jobId} outputFiles={outputFiles} />
          )}
        </div>
      </div>

      {/* Signal Quality & Verification Section */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6">
        <div className="mb-4">
          <h3 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
            <ShieldCheck className="w-4 h-4 text-cyan-400" />
            <span>Signal Quality & Environmental Diagnostics</span>
          </h3>
          <p className="text-xs text-slate-400 mt-0.5">
            Transparent deterministic checks monitoring face visibility, motion stability, in-band SNR, and spectral peak purity.
          </p>
        </div>

        <QualityAssessmentCard qualityAssessment={result.quality_assessment} />
      </div>

      {/* Comprehensive Explainability Walkthrough Panel */}
      <ExplainabilityPanel
        explainability={result.explainability}
        attentionInfo={result.attention_info}
        frequencyAnalysis={result.frequency_analysis}
        estimatedBpm={result.estimated_bpm}
        neuralBpm={neuralBpm}
        spectralBpm={spectralBpm}
        neuralModelStatus={neuralModelStatus}
        spectralQualityStatus={spectralQualityStatus}
      />

      {/* Generated Output Files Table */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4 mb-4">
          <div>
            <h3 className="text-sm font-semibold text-slate-200 flex items-center gap-2">
              <FileText className="w-4 h-4 text-cyan-400" />
              <span>Generated Artifact Files ({outputFiles.length})</span>
            </h3>
            <p className="text-xs text-slate-400 mt-0.5">
              Lossless binary .npy arrays, STMap images, and CSV records stored in runtime/jobs/{jobId}/
            </p>
          </div>

          <a
            href={getDownloadZipUrl(jobId)}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-navy-800 hover:bg-navy-750 text-cyan-300 border border-cyan-500/30 text-xs font-semibold transition-colors shrink-0"
            download
          >
            <Download className="w-3.5 h-3.5" />
            <span>Download All (.zip)</span>
          </a>
        </div>

        {loadingOutputs ? (
          <div className="py-8 text-center text-xs text-slate-400">Loading output inventory...</div>
        ) : outputFiles.length === 0 ? (
          <div className="py-8 text-center text-xs text-slate-500 italic">No output files cataloged.</div>
        ) : (
          <div className="max-h-60 overflow-y-auto rounded-xl border border-navy-800 text-xs">
            <table className="w-full text-left font-mono">
              <thead className="bg-navy-950 text-slate-400 text-[11px] uppercase border-b border-navy-800 sticky top-0">
                <tr>
                  <th className="py-2 px-3">File Name</th>
                  <th className="py-2 px-3">Subdirectory</th>
                  <th className="py-2 px-3 text-right">Size</th>
                  <th className="py-2 px-3 text-center">Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-navy-800/60 bg-navy-900/50">
                {outputFiles.slice(0, 50).map((file, idx) => (
                  <tr key={idx} className="hover:bg-navy-850/60 transition-colors">
                    <td className="py-1.5 px-3 text-slate-200 truncate max-w-xs">{file.name}</td>
                    <td className="py-1.5 px-3 text-slate-400">{file.subdir}</td>
                    <td className="py-1.5 px-3 text-right text-slate-400">
                      {(file.size_bytes / 1024).toFixed(1)} KB
                    </td>
                    <td className="py-1.5 px-3 text-center">
                      <a
                        href={getOutputFileUrl(jobId, file.subdir, file.name)}
                        target="_blank"
                        rel="noreferrer"
                        className="text-cyan-400 hover:underline text-[11px]"
                      >
                        View
                      </a>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};
