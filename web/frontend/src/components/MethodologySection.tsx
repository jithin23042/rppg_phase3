import React from 'react';
import {
  Film,
  ScanFace,
  RotateCw,
  Grid,
  Layers,
  Waves,
  Cpu,
  BrainCircuit,
  Eye,
  Activity,
  AlertTriangle,
  FileCode,
  BookOpen,
} from 'lucide-react';

export const MethodologySection: React.FC = () => {
  const steps = [
    {
      num: 1,
      name: 'Video Reading & Validation',
      module: 'src/video_reader.py',
      icon: Film,
      desc: 'Opens video stream via OpenCV VideoCapture, validates first-frame decodability, frame count, FPS, and extracts resolution metadata.',
    },
    {
      num: 2,
      name: 'MediaPipe Face Detection',
      module: 'src/face_detector.py',
      icon: ScanFace,
      desc: 'Locates human faces using BlazeFace short-range neural detector, extracting high-confidence bounding boxes on each incoming frame.',
    },
    {
      num: 3,
      name: 'Facial Landmark Tracking',
      module: 'src/face_landmarks.py',
      icon: Eye,
      desc: 'MediaPipe FaceLandmarker estimates 478 3D landmarks, tracking left/right iris centers (lmk 468, 473), forehead (10), chin (152), and cheekbones.',
    },
    {
      num: 4,
      name: 'Face Alignment & Cropping',
      module: 'src/face_alignment.py',
      icon: RotateCw,
      desc: 'Computes eye-line rotation angle and applies affine warp (BORDER_REFLECT_101) to horizontalize eyes (0°), outputting normalized 128×128 facial crops.',
    },
    {
      num: 5,
      name: '5×5 Spatial Facial ROI Grid',
      module: 'src/roi_extraction.py',
      icon: Grid,
      desc: 'Partitions 128×128 aligned face into 25 discrete spatial ROIs. Computes average spatial mean [B, G, R] for each region while eliminating non-facial boundaries.',
    },
    {
      num: 6,
      name: 'Spatio-Temporal Map (STMap)',
      module: 'src/stmap_generation.py',
      icon: Layers,
      desc: 'Accumulates 224 consecutive frames into temporal buffers of shape (224, 25, 3), transposes to (25, 224, 3), and transforms to BT.601 YUV float64 colourspace.',
    },
    {
      num: 7,
      name: 'Signal Extraction & Normalization',
      module: 'src/signal_extraction.py',
      icon: Waves,
      desc: 'Fuses YUV channels via linear combination C(i,t) = ⅓Y + ⅓U + ⅓V, aggregates across 25 ROIs into a 1D sequence of length 224, and applies z-score normalization.',
    },
    {
      num: 8,
      name: 'Wavelet Denoising (DWT)',
      module: 'src/wavelet_processing.py',
      icon: Activity,
      desc: 'Applies Discrete Wavelet Transform with Daubechies 4 (db4) wavelet. Uses Median Absolute Deviation (MAD) VisuShrink soft thresholding to isolate pulse waveforms.',
    },
    {
      num: 9,
      name: 'CNN Feature Sequence Extraction',
      module: 'src/cnn_feature_extractor.py',
      icon: Cpu,
      desc: '3-block 1D CNN with BatchNorm and MaxPool maps (1, 1, 224) to (1, 128, 56) temporal feature representations without global pooling.',
    },
    {
      num: 10,
      name: 'BiLSTM Temporal Modeling',
      module: 'src/bilstm_temporal.py',
      icon: BrainCircuit,
      desc: '2-layer Bidirectional LSTM (hidden size 128 per direction) processes 56 temporal steps to capture cardiac pulse periodicity: (56, 128) → (56, 256).',
    },
    {
      num: 11,
      name: 'Additive Attention Mechanism',
      module: 'src/attention_module.py',
      icon: Eye,
      desc: 'Learned additive projection computes temporal importance weights across 56 sequence steps, collapsing features into an attention-weighted 256-D context vector.',
    },
    {
      num: 12,
      name: 'Regression Head (BPM Estimation)',
      module: 'src/regression_head.py',
      icon: Activity,
      desc: '3-layer MLP (256 → 128 → 64 → 1) with ReLU activations and 0.3 dropout produces the final scalar heart rate prediction in Beats Per Minute (BPM).',
    },
  ];

  return (
    <div className="space-y-8 max-w-5xl mx-auto">
      {/* Overview Card */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6 sm:p-8 relative overflow-hidden">
        <div className="flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/80 border border-cyan-500/30 text-cyan-400 text-xs font-medium w-fit mb-4">
          <BookOpen className="w-3.5 h-3.5" />
          <span>Physiological Principles & System Architecture</span>
        </div>
        <h2 className="text-2xl font-bold text-slate-100">
          How PulseVision Estimates Heart Rate from Facial Video
        </h2>
        <p className="mt-3 text-sm text-slate-300 leading-relaxed">
          Remote Photoplethysmography (rPPG) relies on optical absorption properties of human skin. With each ventricular cardiac contraction, blood volume pulses through facial capillaries. 
          Oxygenated hemoglobin absorbs green and blue spectrum wavelengths more strongly than red, modulating ambient light reflected from the skin. 
          PulseVision tracks subtle color fluctuations through a 12-stage automated pipeline.
        </p>
      </div>

      {/* Critical Architecture Distinction Box */}
      <div className="bg-navy-900/90 border-l-4 border-l-cyan-400 border-navy-800 rounded-2xl p-6 shadow-md">
        <div className="flex items-start gap-3">
          <AlertTriangle className="w-5 h-5 text-cyan-400 shrink-0 mt-0.5" />
          <div>
            <h3 className="text-sm font-bold text-slate-100 uppercase tracking-wide">
              Architectural Clarification: CNN–BiLSTM–Attention vs Transformer Variants
            </h3>
            <p className="text-xs text-slate-300 mt-1.5 leading-relaxed">
              The currently implemented, trained, and deployed end-to-end model in this project (<code className="text-cyan-300 font-mono">RPPGModel</code>, saved at <code className="text-cyan-300 font-mono">checkpoints/best_model.pth</code>) 
              is a <strong>1D CNN + 2-layer Bidirectional LSTM + Additive Attention Layer + MLP Regression Head</strong>.
            </p>
            <p className="text-xs text-slate-400 mt-2 leading-relaxed">
              Prospective Transformer or spatio-temporal self-attention variants from recent research literature represent distinct exploratory directions. 
              The backend strictly utilizes this verified 12-stage deep learning pipeline without fabricating speculative metrics.
            </p>
          </div>
        </div>
      </div>

      {/* 12-Stage Visual Stepper */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6 sm:p-8">
        <h3 className="text-base font-bold text-slate-200 mb-6 flex items-center gap-2">
          <FileCode className="w-5 h-5 text-cyan-400" />
          <span>Complete 12-Stage Processing Pipeline</span>
        </h3>

        <div className="grid grid-cols-1 md:grid-cols-2 gap-4">
          {steps.map((stg) => {
            const Icon = stg.icon;
            return (
              <div
                key={stg.num}
                className="p-4 rounded-xl bg-navy-950 border border-navy-800/80 hover:border-cyan-500/30 transition-all flex items-start gap-3.5 group"
              >
                <div className="w-9 h-9 rounded-xl bg-navy-855 border border-cyan-500/20 text-cyan-400 flex items-center justify-center shrink-0 font-mono text-xs font-bold group-hover:bg-cyan-500 group-hover:text-navy-950 transition-colors">
                  <Icon className="w-4 h-4" />
                </div>

                <div className="min-w-0 flex-1">
                  <div className="flex items-center justify-between">
                    <h4 className="text-xs font-bold text-slate-200 group-hover:text-cyan-300 transition-colors">
                      {stg.num}. {stg.name}
                    </h4>
                  </div>
                  <span className="text-[10px] font-mono text-slate-400 block mt-0.5">
                    {stg.module}
                  </span>
                  <p className="text-[11px] text-slate-400 mt-2 leading-relaxed">
                    {stg.desc}
                  </p>
                </div>
              </div>
            );
          })}
        </div>
      </div>

      {/* Technical Parameters Table */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6">
        <h3 className="text-sm font-bold text-slate-200 mb-4 uppercase tracking-wider text-xs">
          Pipeline Specifications & Constants
        </h3>

        <div className="grid grid-cols-2 sm:grid-cols-4 gap-4 text-xs font-mono">
          <div className="p-3 rounded-xl bg-navy-950 border border-navy-800">
            <span className="text-slate-400 text-[10px] block">Temporal Window</span>
            <span className="text-slate-200 font-bold text-sm mt-0.5 block">224 frames</span>
            <span className="text-slate-400 text-[10px]">~7.8s @ 28.67 FPS</span>
          </div>

          <div className="p-3 rounded-xl bg-navy-950 border border-navy-800">
            <span className="text-slate-400 text-[10px] block">Facial ROIs</span>
            <span className="text-slate-200 font-bold text-sm mt-0.5 block">25 (5×5 grid)</span>
            <span className="text-slate-400 text-[10px]">Uniform facial crop</span>
          </div>

          <div className="p-3 rounded-xl bg-navy-950 border border-navy-800">
            <span className="text-slate-400 text-[10px] block">Color Space</span>
            <span className="text-slate-200 font-bold text-sm mt-0.5 block">BT.601 YUV</span>
            <span className="text-slate-400 text-[10px]">Float64 precision</span>
          </div>

          <div className="p-3 rounded-xl bg-navy-950 border border-navy-800">
            <span className="text-slate-400 text-[10px] block">Wavelet Transform</span>
            <span className="text-slate-200 font-bold text-sm mt-0.5 block">Daubechies 4</span>
            <span className="text-slate-400 text-[10px]">Soft VisuShrink (MAD)</span>
          </div>
        </div>
      </div>
    </div>
  );
};
