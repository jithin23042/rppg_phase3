import React, { useState } from 'react';
import { ExplainabilityInfo, AttentionInfo, FrequencyAnalysis } from '../types/api';
import {
  Brain,
  Layers,
  Waves,
  Eye,
  Radio,
  AlertTriangle,
  FileCheck,
  ChevronDown,
  ChevronUp,
  Cpu,
} from 'lucide-react';

interface ExplainabilityPanelProps {
  explainability?: ExplainabilityInfo;
  attentionInfo?: AttentionInfo;
  frequencyAnalysis?: FrequencyAnalysis | null;
  estimatedBpm?: number;
  neuralBpm?: number;
  spectralBpm?: number;
  neuralModelStatus?: string;
  spectralQualityStatus?: string;
}

export const ExplainabilityPanel: React.FC<ExplainabilityPanelProps> = ({
  explainability,
  attentionInfo,
  frequencyAnalysis,
  estimatedBpm,
  neuralBpm,
  spectralBpm,
  neuralModelStatus,
  spectralQualityStatus,
}) => {
  const [activeTab, setActiveTab] = useState<'pipeline' | 'signal' | 'model' | 'attention' | 'caveats'>('pipeline');
  const [showDisclaimer, setShowDisclaimer] = useState<boolean>(true);

  return (
    <div className="bg-navy-900 border border-navy-800 rounded-2xl overflow-hidden space-y-4 p-6">
      {/* Title & Overview */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-3 border-b border-navy-800 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <span className="p-1.5 rounded-lg bg-cyan-500/10 text-cyan-400 border border-cyan-500/30">
              <Brain className="w-4 h-4" />
            </span>
            <h3 className="text-sm font-bold text-slate-100 uppercase tracking-wider">
              Explainability & Methodology Transparency
            </h3>
          </div>
          <p className="text-xs text-slate-400 mt-1">
            Deterministic step-by-step documentation of the mathematical and neural operations transforming facial video into heart rate metrics.
          </p>
        </div>

        {neuralBpm !== undefined && (
          <div className="flex items-center gap-2 px-3 py-1.5 rounded-xl bg-navy-950 border border-navy-750 text-xs font-mono">
            <span className="text-slate-400">Neural Output:</span>
            <strong className="text-cyan-400">{neuralBpm.toFixed(1)} BPM</strong>
            {neuralModelStatus === 'unreliable' && (
              <span className="text-[10px] uppercase font-bold px-1.5 py-0.2 rounded bg-amber-950/80 border border-amber-500/40 text-amber-300">
                Unreliable
              </span>
            )}
          </div>
        )}
      </div>

      {/* Navigation tabs */}
      <div className="flex items-center gap-1.5 overflow-x-auto pb-1 text-xs font-medium">
        <button
          onClick={() => setActiveTab('pipeline')}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
            activeTab === 'pipeline'
              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Layers className="w-3.5 h-3.5" />
          <span>1. Pipeline Stages</span>
        </button>

        <button
          onClick={() => setActiveTab('signal')}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
            activeTab === 'signal'
              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Waves className="w-3.5 h-3.5" />
          <span>2. Signal & Denoising</span>
        </button>

        <button
          onClick={() => setActiveTab('model')}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
            activeTab === 'model'
              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Cpu className="w-3.5 h-3.5" />
          <span>3. Neural vs Spectral</span>
        </button>

        <button
          onClick={() => setActiveTab('attention')}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
            activeTab === 'attention'
              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <Eye className="w-3.5 h-3.5" />
          <span>4. Attention Architecture</span>
        </button>

        <button
          onClick={() => setActiveTab('caveats')}
          className={`flex items-center gap-1.5 px-3 py-1.5 rounded-lg transition-all ${
            activeTab === 'caveats'
              ? 'bg-cyan-500/20 text-cyan-300 border border-cyan-500/40'
              : 'text-slate-400 hover:text-slate-200'
          }`}
        >
          <AlertTriangle className="w-3.5 h-3.5" />
          <span>5. Caveats & Motion</span>
        </button>
      </div>

      {/* Tab Panels */}
      <div className="bg-navy-950/70 p-5 rounded-xl border border-navy-800 text-xs text-slate-300 leading-relaxed">
        {activeTab === 'pipeline' && (
          <div className="space-y-4">
            <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
              End-to-End 10-Stage Processing Architecture
            </h4>
            <p>
              The remote photoplethysmography (rPPG) pipeline translates subtle subsurface diffuse hemoglobin reflections from ambient light into a verified cardiovascular metric through ten sequential stages:
            </p>

            <ol className="list-decimal list-inside space-y-2 text-slate-400 pl-1 font-sans">
              <li>
                <strong className="text-slate-200">Video Decoding & Frame Sampling:</strong> High-precision OpenCV reader decoding standard RGB frames at native frame rate (e.g., 28.67–30 FPS).
              </li>
              <li>
                <strong className="text-slate-200">MediaPipe BlazeFace Detection:</strong> Sub-millisecond face localization detecting bounding box coordinates and six canonical facial anchor points.
              </li>
              <li>
                <strong className="text-slate-200">478-Landmark 3D Mesh Extraction:</strong> Dense facial topology estimation identifying pupil centers, nasal tip, and contour boundaries.
              </li>
              <li>
                <strong className="text-slate-200">Affine Face Normalization:</strong> Similarity transformation rotating the face to horizontal eye-line alignment and cropping to standardized 128×128 dimensions.
              </li>
              <li>
                <strong className="text-slate-200">5×5 Spatial ROI Grid:</strong> Partitioning the facial mask into 25 localized regions of interest (cheeks, forehead, chin) to separate vascular skin regions from specular highlights.
              </li>
              <li>
                <strong className="text-slate-200">BT.601 YUV STMap Generation:</strong> Spatial averaging per ROI across 224 consecutive frames into a compact 25×224 Spatio-Temporal Map.
              </li>
              <li>
                <strong className="text-slate-200">Physiological Signal Extraction:</strong> Multi-channel fusion (α=1/3, β=1/3, γ=1/3) across ROIs followed by zero-mean unit-variance z-score normalization.
              </li>
              <li>
                <strong className="text-slate-200">Wavelet Denoising (db4):</strong> Discrete Wavelet Transform with VisuShrink soft thresholding removing camera sensor noise and motion flicker.
              </li>
              <li>
                <strong className="text-slate-200">Deep Neural Modeling:</strong> 1D Convolutional feature extraction and Bidirectional LSTM temporal recurrent sequence modeling.
              </li>
              <li>
                <strong className="text-slate-200">Temporal Attention & Regression:</strong> 56-step additive attention weighting high-saliency intervals and predicting window-by-window heart rate (BPM).
              </li>
            </ol>
          </div>
        )}

        {activeTab === 'signal' && (
          <div className="space-y-4">
            <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
              Hemodynamic Signal Extraction & Wavelet Denoising
            </h4>
            <div className="space-y-3">
              <div className="p-3 rounded-lg bg-navy-900 border border-navy-800">
                <span className="text-slate-200 font-semibold block mb-1">
                  BT.601 YUV Color Space Transformation
                </span>
                <p className="text-slate-400">
                  Human skin exhibits optical absorption characteristics where light penetrates dermal layers and is modulated by pulsatile blood volume. BT.601 luma and chrominance decomposition isolates hemodynamic modulations:
                </p>
                <div className="mt-2 font-mono text-[11px] bg-navy-950 p-2 rounded border border-navy-850 text-cyan-300">
                  Y = 0.299·R + 0.587·G + 0.114·B<br />
                  U = -0.1687·R - 0.3313·G + 0.5·B + 128<br />
                  V = 0.5·R - 0.4187·G - 0.0813·B + 128
                </div>
              </div>

              <div className="p-3 rounded-lg bg-navy-900 border border-navy-800">
                <span className="text-slate-200 font-semibold block mb-1">
                  Discrete Wavelet Transform (Daubechies 4)
                </span>
                <p className="text-slate-400">
                  Stage 8 applies a Discrete Wavelet Transform (<code className="text-cyan-300 font-mono">db4</code>) decomposition. Noise variance is estimated using the Median Absolute Deviation (MAD) of the finest detail coefficients:
                </p>
                <div className="mt-2 font-mono text-[11px] bg-navy-950 p-2 rounded border border-navy-850 text-cyan-300">
                  σ = median(|d₁|) / 0.6745<br />
                  Threshold λ = σ · √(2 · ln(N)) &emsp; [VisuShrink Universal Soft Thresholding]
                </div>
                <p className="text-slate-400 mt-2">
                  This shrinks non-physiological high-frequency white noise while preserving the hemodynamic cardiac systolic inflection points.
                </p>
              </div>
            </div>
          </div>
        )}

        {activeTab === 'model' && (
          <div className="space-y-4">
            <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
              Neural Network Inference vs Optical Spectral Estimation (POS + FFT)
            </h4>
            <p>
              PulseVision evaluates heart rate through two independent, corroborating methodologies:
            </p>

            <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
              <div className="p-3.5 rounded-xl bg-navy-900 border border-navy-800 space-y-2">
                <span className="text-cyan-300 font-bold flex items-center gap-1.5">
                  <Cpu className="w-4 h-4" />
                  <span>1. Neural Regression</span>
                </span>
                <p className="text-slate-400 text-[11px]">
                  Trained end-to-end on benchmark clinical datasets. Learns temporal dynamics and micro-pulsatile morphology through 1D CNNs, BiLSTM, and temporal attention.
                </p>
                <div className="font-mono text-[11px] text-slate-300 pt-1 border-t border-navy-800">
                  Output: <strong>{neuralBpm !== undefined ? neuralBpm.toFixed(1) : (estimatedBpm?.toFixed(1) || '—')} BPM</strong>
                  {neuralModelStatus === 'unreliable' && (
                    <span className="text-amber-400 block text-[10px] mt-0.5 font-semibold">
                      Status: Unreliable (Near-constant predictions)
                    </span>
                  )}
                </div>
              </div>

              <div className="p-3.5 rounded-xl bg-navy-900 border border-navy-800 space-y-2">
                <span className="text-cyan-300 font-bold flex items-center gap-1.5">
                  <Radio className="w-4 h-4" />
                  <span>2. Optical Spectral Estimation (POS + FFT)</span>
                </span>
                <p className="text-slate-400 text-[11px]">
                  Fourier spectral analysis on reconstructed optical signals (POS / CHROM / Green). Directly identifies the maximal power spectral peak in the physiological cardiac band [0.7, 3.0] Hz (42–180 BPM).
                </p>
                <div className="font-mono text-[11px] text-slate-300 pt-1 border-t border-navy-800">
                  Output: <strong>{spectralBpm !== undefined ? spectralBpm.toFixed(1) : (frequencyAnalysis?.dominant_frequency_bpm.toFixed(1) || '—')} BPM</strong>
                  {frequencyAnalysis && (
                    <span className="text-slate-400 block text-[10px]">
                      SNR: {frequencyAnalysis.snr_db.toFixed(1)} dB • Δ: {frequencyAnalysis.model_spectral_diff_bpm.toFixed(1)} BPM
                    </span>
                  )}
                  {spectralQualityStatus && (
                    <span className="text-slate-400 block text-[10px] uppercase font-mono">
                      Quality: {spectralQualityStatus}
                    </span>
                  )}
                </div>
              </div>
            </div>

            <p className="text-[11px] text-slate-400">
              Agreement between these two disparate computational approaches provides strong mathematical confirmation of biometric validity.
            </p>
          </div>
        )}

        {activeTab === 'attention' && (
          <div className="space-y-4">
            <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
              Model Attention Mechanism & Architecture Constraint
            </h4>

            <div className="p-3 rounded-lg bg-navy-900 border border-navy-800 space-y-2">
              <span className="text-slate-200 font-semibold block">
                1D Additive Temporal Attention (56 Sequence Steps)
              </span>
              <p className="text-slate-400 text-[11px]">
                The PyTorch <code className="text-cyan-300 font-mono">RPPGModel</code> contains an attention module that operates on the output of the bidirectional LSTM:
              </p>
              <div className="font-mono text-[11px] bg-navy-950 p-2 rounded border border-navy-850 text-cyan-300">
                Score(hₜ) = vᵀ · tanh(W · hₜ + b)<br />
                αₜ = exp(Score(hₜ)) / Σ exp(Score(hᵢ))<br />
                Context = Σ αₜ · hₜ
              </div>
              <p className="text-slate-400 text-[11px]">
                The weights αₜ represent the relative importance of each downsampled temporal interval (56 steps across the 224-frame window). Peaks in attention indicate intervals where the cardiac waveform is cleanest and least corrupted by head motion.
              </p>
            </div>

            {/* Architecture honesty callout */}
            <div className="p-3 rounded-lg bg-navy-950 border border-cyan-500/30 space-y-1.5">
              <span className="text-cyan-400 font-semibold text-xs flex items-center gap-1.5">
                <FileCheck className="w-3.5 h-3.5" />
                <span>Architecture Transparency: Why No Spatial Attention Heatmap?</span>
              </span>
              <p className="text-slate-400 text-[11px] leading-relaxed">
                {attentionInfo?.architecture_explanation || (
                  'In this model architecture, the 25 facial ROIs are spatially averaged into a 1D scalar pulse series in Stage 7 prior to neural network ingestion. The neural model processes only a 1D temporal signal. Consequently, spatial 2D attention heatmaps over the face do not exist in the model weights and are not fabricated.'
                )}
              </p>
            </div>
          </div>
        )}

        {activeTab === 'caveats' && (
          <div className="space-y-4">
            <h4 className="text-xs font-bold uppercase tracking-wider text-cyan-400">
              Physical & Environmental Sensitivity Factors
            </h4>
            <p>
              Contactless optical photoplethysmography is inherently susceptible to external environmental perturbations:
            </p>

            <div className="space-y-2 text-slate-400 text-[11px]">
              <div className="p-2.5 rounded-lg bg-navy-900 border border-navy-800">
                <strong className="text-slate-200">Head Movement & Facial Dynamics:</strong> Yaw, pitch, or roll rotation alters specular reflection angles. PulseVision tracks eye-line angles and warns when angular standard deviation exceeds 3.0°.
              </div>
              <div className="p-2.5 rounded-lg bg-navy-900 border border-navy-800">
                <strong className="text-slate-200">Illumination Instability:</strong> Fluorescent lighting or AC-powered light bulbs may induce 50/60 Hz flicker, while ambient shifts introduce low-frequency baseline drifts.
              </div>
              <div className="p-2.5 rounded-lg bg-navy-900 border border-navy-800">
                <strong className="text-slate-200">Video Compression Artifacts:</strong> Lossy video encoding (e.g., highly compressed H.264 macroblocks) smooths micro-capillary color variations. Uncompressed or high-bitrate video provides superior SNR.
              </div>
            </div>
          </div>
        )}
      </div>

      {/* Mandatory Medical Disclaimer Banner */}
      <div className="border border-navy-800 bg-navy-950/80 rounded-xl overflow-hidden">
        <button
          onClick={() => setShowDisclaimer(!showDisclaimer)}
          className="w-full flex items-center justify-between p-3 text-xs font-semibold text-slate-300 hover:bg-navy-900/60 transition-colors"
        >
          <div className="flex items-center gap-2 text-amber-400">
            <AlertTriangle className="w-4 h-4" />
            <span>Academic & Medical Device Regulatory Disclaimer</span>
          </div>
          {showDisclaimer ? <ChevronUp className="w-4 h-4 text-slate-400" /> : <ChevronDown className="w-4 h-4 text-slate-400" />}
        </button>

        {showDisclaimer && (
          <div className="px-4 pb-4 pt-1 text-[11px] text-slate-400 border-t border-navy-800/80 leading-relaxed space-y-2">
            <p>
              {explainability?.disclaimer || (
                'PulseVision is an academic research prototype developed as a B.Tech Computer Science capstone project demonstrating contactless remote photoplethysmography (rPPG). It is NOT a certified medical diagnostic device (FDA, CE, or ISO 13485 compliant) and MUST NOT be used for clinical diagnosis, critical patient monitoring, or treatment decisions.'
              )}
            </p>
            <p className="text-slate-500">
              For any medical concerns or cardiovascular symptoms, consult a qualified healthcare provider with certified clinical diagnostic equipment.
            </p>
          </div>
        )}
      </div>
    </div>
  );
};
