import React, { useEffect, useRef } from 'react';
import { JobStatusResponse, LogEntry } from '../types/api';
import {
  Activity,
  CheckCircle2,
  AlertOctagon,
  Clock,
  Terminal,
  Cpu,
  Layers,
  Waves,
  Eye,
  Film,
} from 'lucide-react';

interface ProgressSectionProps {
  status: JobStatusResponse | null;
  onCancelOrReset: () => void;
  onViewResults: () => void;
}

const STAGES = [
  { number: 1, name: 'Video Loading', icon: Film, desc: 'Decodes video stream and extracts metadata' },
  { number: 2, name: 'Face Detection & Alignment', icon: Eye, desc: 'MediaPipe detection, landmark mesh & 128×128 affine crop' },
  { number: 3, name: 'STMap Generation', icon: Layers, desc: '5×5 spatial ROI decomposition & BT.601 YUV buffering' },
  { number: 4, name: 'Signal Extraction', icon: Waves, desc: 'YUV channel fusion & 25-ROI temporal averaging' },
  { number: 5, name: 'Wavelet Denoising', icon: Activity, desc: 'Discrete Wavelet Transform (db4) soft thresholding' },
  { number: 6, name: 'CNN Feature Extraction', icon: Cpu, desc: '3-block 1D CNN temporal sequence mapping (128×56)' },
  { number: 7, name: 'BiLSTM Temporal Learning', icon: Layers, desc: '2-layer bidirectional LSTM temporal context (56×256)' },
  { number: 8, name: 'Attention Mechanism', icon: Eye, desc: 'Additive attention temporal weighting (256 context vector)' },
  { number: 9, name: 'Heart Rate Regression', icon: Activity, desc: '3-layer MLP inference predicting window BPM' },
  { number: 10, name: 'Result Generation', icon: CheckCircle2, desc: 'Generates visualizations, CSV metrics & ZIP bundle' },
];

export const ProgressSection: React.FC<ProgressSectionProps> = ({
  status,
  onCancelOrReset,
  onViewResults,
}) => {
  const logEndRef = useRef<HTMLDivElement>(null);

  // Auto-scroll log console
  useEffect(() => {
    logEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [status?.logs]);

  if (!status) {
    return (
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-12 text-center">
        <Activity className="w-8 h-8 text-cyan-400 animate-spin mx-auto mb-3" />
        <p className="text-sm text-slate-300">Initializing pipeline task...</p>
      </div>
    );
  }

  const isCompleted = status.status === 'completed';
  const isFailed = status.status === 'failed';

  return (
    <div className="space-y-6">
      {/* Header Status Card */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6 relative overflow-hidden">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
          <div>
            <div className="flex items-center gap-2 mb-1">
              <span className="text-xs font-mono uppercase px-2 py-0.5 rounded bg-navy-800 border border-navy-750 text-slate-300">
                Job ID: {status.job_id}
              </span>
              {status.video_filename && (
                <span className="text-xs text-slate-400 font-mono">
                  ({status.video_filename})
                </span>
              )}
            </div>
            <h2 className="text-xl font-bold text-slate-100 flex items-center gap-2">
              {isCompleted ? (
                <>
                  <CheckCircle2 className="w-5 h-5 text-emerald-400" />
                  <span>Analysis Completed Successfully</span>
                </>
              ) : isFailed ? (
                <>
                  <AlertOctagon className="w-5 h-5 text-rose-400" />
                  <span>Pipeline Execution Failed</span>
                </>
              ) : (
                <>
                  <Activity className="w-5 h-5 text-cyan-400 animate-pulse-cyan" />
                  <span>Analyzing Video in Background</span>
                </>
              )}
            </h2>
          </div>

          <div className="flex items-center gap-4 text-xs font-mono text-slate-400 bg-navy-950/80 px-3.5 py-2 rounded-xl border border-navy-800">
            <div className="flex items-center gap-1.5">
              <Clock className="w-3.5 h-3.5 text-cyan-400" />
              <span>Elapsed: {status.elapsed_seconds.toFixed(1)}s</span>
            </div>
            {status.total_frames > 0 && (
              <div className="border-l border-navy-750 pl-4">
                <span>Frames: {status.frames_processed} / {status.total_frames}</span>
              </div>
            )}
          </div>
        </div>

        {/* Real Progress Bar */}
        <div className="mt-6">
          <div className="flex justify-between text-xs mb-1.5 font-medium">
            <span className="text-slate-300">
              Stage {status.stage_number || 1} of 10: <span className="text-cyan-400 font-semibold">{status.stage || 'Initializing'}</span>
            </span>
            <span className="font-mono text-cyan-300">{status.progress}%</span>
          </div>
          <div className="w-full bg-navy-950 rounded-full h-3 p-0.5 border border-navy-750 overflow-hidden">
            <div
              className={`h-full rounded-full transition-all duration-300 ${
                isFailed
                  ? 'bg-rose-500'
                  : isCompleted
                  ? 'bg-gradient-to-r from-emerald-500 to-cyan-400'
                  : 'bg-gradient-to-r from-cyan-500 via-blue-500 to-cyan-400 shadow-sm shadow-cyan-400/50'
              }`}
              style={{ width: `${Math.max(status.progress, 2)}%` }}
            />
          </div>
        </div>

        {/* Failed error banner */}
        {isFailed && status.error && (
          <div className="mt-4 p-4 rounded-xl bg-rose-950/60 border border-rose-500/40 text-rose-300 text-xs sm:text-sm">
            <p className="font-semibold text-rose-200">Execution Error:</p>
            <p className="font-mono mt-1 text-rose-300/90 whitespace-pre-wrap">{status.error}</p>
          </div>
        )}

        {/* Completed CTA */}
        {isCompleted && (
          <div className="mt-6 flex flex-col sm:flex-row items-center justify-between gap-4 p-4 rounded-xl bg-emerald-950/40 border border-emerald-500/30">
            <div className="text-xs text-emerald-300">
              Instantaneous heart rate estimation and diagnostic signal artifacts are ready.
            </div>
            <div className="flex items-center gap-3">
              <button
                onClick={onCancelOrReset}
                className="px-3.5 py-1.5 rounded-lg border border-navy-750 text-xs font-medium text-slate-300 hover:bg-navy-800 transition-colors"
              >
                Analyze Another
              </button>
              <button
                onClick={onViewResults}
                className="px-5 py-2 rounded-lg bg-cyan-500 text-navy-950 text-xs font-bold hover:bg-cyan-400 shadow-md shadow-cyan-950 transition-all flex items-center gap-1.5"
              >
                <span>View Full Dashboard</span>
                <CheckCircle2 className="w-4 h-4" />
              </button>
            </div>
          </div>
        )}
      </div>

      {/* Grid: Pipeline Stages Stepper + Live Console Logs */}
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6">
        {/* Left: 10 Stages Stepper */}
        <div className="lg:col-span-5 bg-navy-900 border border-navy-800 rounded-2xl p-5">
          <h3 className="text-xs font-bold uppercase tracking-wider text-slate-400 mb-4 flex items-center gap-2">
            <Layers className="w-3.5 h-3.5 text-cyan-400" />
            <span>Pipeline Architecture Execution</span>
          </h3>

          <div className="space-y-2">
            {STAGES.map((stg) => {
              const Icon = stg.icon;
              const isDone = status.stage_number > stg.number || isCompleted;
              const isCurrent = status.stage_number === stg.number && !isCompleted && !isFailed;

              return (
                <div
                  key={stg.number}
                  className={`flex items-start gap-3 p-2.5 rounded-xl transition-all border ${
                    isCurrent
                      ? 'bg-cyan-950/40 border-cyan-500/40 shadow-sm shadow-cyan-950'
                      : isDone
                      ? 'bg-navy-950/50 border-navy-800/80 text-slate-300'
                      : 'bg-navy-950/20 border-transparent text-slate-500 opacity-60'
                  }`}
                >
                  <div
                    className={`w-7 h-7 rounded-lg flex items-center justify-center shrink-0 text-xs font-bold ${
                      isDone
                        ? 'bg-emerald-950 text-emerald-400 border border-emerald-500/30'
                        : isCurrent
                        ? 'bg-cyan-500 text-navy-950 animate-pulse'
                        : 'bg-navy-800 text-slate-400'
                    }`}
                  >
                    {isDone ? <CheckCircle2 className="w-4 h-4" /> : <Icon className="w-3.5 h-3.5" />}
                  </div>

                  <div className="min-w-0 flex-1">
                    <div className="flex items-center justify-between">
                      <p className={`text-xs font-semibold ${isCurrent ? 'text-cyan-300' : 'text-slate-200'}`}>
                        {stg.name}
                      </p>
                      {isCurrent && (
                        <span className="text-[10px] font-mono font-medium px-1.5 py-0.5 rounded bg-cyan-950 border border-cyan-500/40 text-cyan-400">
                          Active
                        </span>
                      )}
                    </div>
                    <p className="text-[11px] text-slate-400 mt-0.5 leading-snug">
                      {stg.desc}
                    </p>
                  </div>
                </div>
              );
            })}
          </div>
        </div>

        {/* Right: Real-time Terminal Log Console */}
        <div className="lg:col-span-7 bg-navy-950 border border-navy-800 rounded-2xl p-5 flex flex-col h-[520px]">
          <div className="flex items-center justify-between pb-3 border-b border-navy-800 text-xs">
            <div className="flex items-center gap-2 text-slate-300 font-mono">
              <Terminal className="w-4 h-4 text-cyan-400" />
              <span>Real-Time Diagnostic Logs</span>
            </div>
            <span className="text-[11px] font-mono text-slate-500">
              {status.logs?.length || 0} events
            </span>
          </div>

          <div className="flex-1 overflow-y-auto font-mono text-xs p-3 space-y-1.5 selection:bg-cyan-500/20">
            {(!status.logs || status.logs.length === 0) ? (
              <p className="text-slate-500 italic">Awaiting pipeline messages from server...</p>
            ) : (
              status.logs.map((log: LogEntry, i: number) => {
                const isErr = log.level === 'error';
                const isWarn = log.level === 'warning';
                return (
                  <div key={i} className="flex items-start gap-2 leading-relaxed">
                    <span className="text-slate-500 shrink-0 select-none">[{log.timestamp}]</span>
                    <span
                      className={`px-1 rounded text-[10px] font-bold uppercase shrink-0 ${
                        isErr
                          ? 'bg-rose-950 text-rose-400'
                          : isWarn
                          ? 'bg-amber-950 text-amber-400'
                          : 'bg-navy-800 text-cyan-400'
                      }`}
                    >
                      {log.level}
                    </span>
                    <span className={isErr ? 'text-rose-300' : isWarn ? 'text-amber-300' : 'text-slate-300'}>
                      {log.message}
                    </span>
                  </div>
                );
              })
            )}
            <div ref={logEndRef} />
          </div>

          {/* Console footer */}
          <div className="pt-2 border-t border-navy-800 flex justify-between items-center text-[11px] text-slate-500">
            <span>Direct EventStream from /api/status/{status.job_id}</span>
            {isFailed && (
              <button
                onClick={onCancelOrReset}
                className="text-xs text-rose-400 hover:text-rose-300 font-medium underline"
              >
                Reset and retry
              </button>
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
