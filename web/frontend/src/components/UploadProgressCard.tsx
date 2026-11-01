import React from 'react';
import { UploadProgressInfo } from '../types/api';
import { Upload, ArrowUpRight, Clock, Zap, X, CheckCircle2, Loader2, HardDrive } from 'lucide-react';

interface UploadProgressCardProps {
  filename: string;
  fileSizeBytes: number;
  progress: UploadProgressInfo | null;
  onCancel: () => void;
}

export const UploadProgressCard: React.FC<UploadProgressCardProps> = ({
  filename,
  fileSizeBytes,
  progress,
  onCancel,
}) => {
  const percent = progress ? progress.percent : 0;
  const isComplete = progress ? progress.isComplete : false;

  const formatBytes = (bytes: number): string => {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  };

  const formatSpeed = (bytesPerSec: number): string => {
    if (bytesPerSec <= 0) return 'Calculating...';
    if (bytesPerSec < 1024 * 1024) return `${(bytesPerSec / 1024).toFixed(1)} KB/s`;
    return `${(bytesPerSec / (1024 * 1024)).toFixed(1)} MB/s`;
  };

  const formatTime = (seconds: number): string => {
    if (seconds <= 0 || !isFinite(seconds)) return '--';
    if (seconds < 60) return `${seconds}s`;
    const mins = Math.floor(seconds / 60);
    const secs = seconds % 60;
    return `${mins}m ${secs}s`;
  };

  const loadedFormatted = formatBytes(progress?.loadedBytes || 0);
  const totalFormatted = formatBytes(fileSizeBytes);

  return (
    <div className="bg-navy-900 border border-cyan-500/40 rounded-2xl p-6 sm:p-8 relative overflow-hidden shadow-2xl shadow-cyan-950/40 space-y-6">
      {/* Background glow */}
      <div className="absolute -right-20 -bottom-20 w-72 h-72 bg-cyan-500/10 rounded-full blur-3xl pointer-events-none" />

      {/* Header */}
      <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
        <div>
          <div className="flex items-center gap-2 mb-1.5">
            <span className="text-xs font-mono font-bold uppercase px-2.5 py-0.5 rounded bg-cyan-950/80 border border-cyan-500/40 text-cyan-400 flex items-center gap-1.5">
              <Upload className="w-3.5 h-3.5 animate-pulse" />
              <span>Step 0 of 10: Video Stream Transfer</span>
            </span>
            <span className="text-xs font-mono text-slate-400">
              Max 3 GB (3072 MB)
            </span>
          </div>
          <h3 className="text-xl font-bold text-slate-100 flex items-center gap-2">
            {isComplete ? (
              <>
                <Loader2 className="w-5 h-5 text-cyan-400 animate-spin" />
                <span>Finalizing Upload & Initializing Job</span>
              </>
            ) : (
              <>
                <ArrowUpRight className="w-5 h-5 text-cyan-400" />
                <span>Uploading Large Video to Server</span>
              </>
            )}
          </h3>
          <p className="text-xs text-slate-400 mt-1">
            Streaming video directly to disk buffer without loading complete payload into memory.
          </p>
        </div>

        {!isComplete && (
          <button
            onClick={onCancel}
            className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-navy-750 text-xs font-medium text-slate-400 hover:text-rose-400 hover:border-rose-900/60 hover:bg-rose-950/30 transition-colors"
          >
            <X className="w-3.5 h-3.5" />
            <span>Cancel Upload</span>
          </button>
        )}
      </div>

      {/* File & Percentage Status Card */}
      <div className="p-4 rounded-xl bg-navy-950/80 border border-navy-800 space-y-3">
        <div className="flex flex-col sm:flex-row items-start sm:items-center justify-between gap-2">
          <div className="min-w-0">
            <span className="text-[10px] font-mono uppercase tracking-wider text-slate-500 block">Target Video File</span>
            <span className="text-sm font-semibold text-slate-200 block truncate" title={filename}>
              {filename}
            </span>
          </div>
          <div className="text-right shrink-0">
            <span className="text-2xl sm:text-3xl font-black font-mono text-cyan-400">
              {percent}%
            </span>
          </div>
        </div>

        {/* Custom Progress Bar */}
        <div className="w-full h-3 bg-navy-850 rounded-full overflow-hidden p-0.5 border border-navy-750">
          <div
            className="h-full bg-gradient-to-r from-cyan-500 via-cyan-400 to-blue-500 rounded-full transition-all duration-200 shadow-sm shadow-cyan-400/50"
            style={{ width: `${percent}%` }}
          />
        </div>

        {/* Status text */}
        <div className="flex items-center justify-between text-xs font-mono text-slate-400 pt-1">
          <span>{loadedFormatted} transferred</span>
          <span>{totalFormatted} total</span>
        </div>
      </div>

      {/* Real-time Telemetry Grid */}
      <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
        <div className="bg-navy-950/60 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-500 flex items-center gap-1">
            <HardDrive className="w-3 h-3 text-cyan-400" />
            <span>Transferred</span>
          </span>
          <span className="text-sm font-bold font-mono text-slate-200 mt-1 block">
            {loadedFormatted}
          </span>
          <span className="text-[10px] text-slate-500 font-mono">
            of {totalFormatted}
          </span>
        </div>

        <div className="bg-navy-950/60 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-500 flex items-center gap-1">
            <Zap className="w-3 h-3 text-cyan-400" />
            <span>Transfer Speed</span>
          </span>
          <span className="text-sm font-bold font-mono text-cyan-300 mt-1 block">
            {formatSpeed(progress?.speedBytesPerSec || 0)}
          </span>
          <span className="text-[10px] text-slate-500 font-mono">
            Dynamic average
          </span>
        </div>

        <div className="bg-navy-950/60 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-500 flex items-center gap-1">
            <Clock className="w-3 h-3 text-cyan-400" />
            <span>Estimated Remaining</span>
          </span>
          <span className="text-sm font-bold font-mono text-slate-200 mt-1 block">
            {isComplete ? '0s' : formatTime(progress?.estimatedRemainingSec || 0)}
          </span>
          <span className="text-[10px] text-slate-500 font-mono">
            {isComplete ? 'Transfer done' : 'Based on current speed'}
          </span>
        </div>

        <div className="bg-navy-950/60 p-3 rounded-xl border border-navy-800">
          <span className="text-[10px] uppercase font-mono text-slate-500 flex items-center gap-1">
            <CheckCircle2 className="w-3 h-3 text-cyan-400" />
            <span>Server Buffer</span>
          </span>
          <span className="text-sm font-bold font-mono text-slate-200 mt-1 block">
            4 MB Chunked
          </span>
          <span className="text-[10px] text-slate-500 font-mono">
            Zero RAM bloat
          </span>
        </div>
      </div>

      {/* Completion message */}
      {isComplete && (
        <div className="p-3.5 rounded-xl bg-cyan-950/50 border border-cyan-500/40 text-xs text-cyan-300 flex items-center gap-2.5">
          <Loader2 className="w-4 h-4 text-cyan-400 animate-spin shrink-0" />
          <span>
            100% uploaded ({totalFormatted}). Server is creating analysis workspace and starting background workers...
          </span>
        </div>
      )}
    </div>
  );
};

