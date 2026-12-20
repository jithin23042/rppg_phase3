import React, { useState, useRef, useId } from 'react';
import { Upload, Video, FileVideo, AlertCircle, X, ArrowRight, ShieldCheck, Film, FileText } from 'lucide-react';

interface UploadSectionProps {
  onStartAnalysis: (file: File, groundTruthFile?: File) => void;
  disabled?: boolean;
}

const ALLOWED_EXTENSIONS = ['.avi', '.mp4', '.mov', '.mkv', '.webm'];
const MAX_FILE_SIZE_BYTES = 3 * 1024 * 1024 * 1024; // 3 GB (3072 MB)
const MAX_GROUND_TRUTH_SIZE_BYTES = 10 * 1024 * 1024;

export const UploadSection: React.FC<UploadSectionProps> = ({ onStartAnalysis, disabled }) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [groundTruthFile, setGroundTruthFile] = useState<File | null>(null);
  const [groundTruthError, setGroundTruthError] = useState<string | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isDragOver, setIsDragOver] = useState<boolean>(false);
  const fileInputRef = useRef<HTMLInputElement>(null);
  const groundTruthInputRef = useRef<HTMLInputElement>(null);
  const fileInputId = useId();

  const validateAndSetFile = (file: File) => {
    setError(null);

    // Extension check
    const extension = '.' + file.name.split('.').pop()?.toLowerCase();
    if (!ALLOWED_EXTENSIONS.includes(extension)) {
      setError(`Unsupported file format (${extension}). Accepted formats: ${ALLOWED_EXTENSIONS.join(', ')}`);
      setSelectedFile(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
      return;
    }

    // Size check
    if (file.size > MAX_FILE_SIZE_BYTES) {
      const gbSize = (file.size / (1024 * 1024 * 1024)).toFixed(2);
      setError(`File size (${gbSize} GB) exceeds maximum allowed limit of 3 GB (3072 MB).`);
      setSelectedFile(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
      return;
    }

    if (file.size === 0) {
      setError('Selected file is empty (0 bytes). Please select a valid video.');
      setSelectedFile(null);
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      setPreviewUrl(null);
      return;
    }

    setSelectedFile(file);

    // Create preview URL if browser can decode (mp4, webm) and file size is reasonable (< 300 MB)
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    if ((file.type.startsWith('video/') || extension === '.mp4' || extension === '.webm') && file.size <= 300 * 1024 * 1024) {
      try {
        const url = URL.createObjectURL(file);
        setPreviewUrl(url);
      } catch {
        setPreviewUrl(null);
      }
    } else {
      setPreviewUrl(null);
    }
  };

  const handleDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    if (!disabled) setIsDragOver(true);
  };

  const handleDragLeave = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
  };

  const handleDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragOver(false);
    if (disabled) return;

    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      validateAndSetFile(e.dataTransfer.files[0]);
    }
  };

  const handleFileChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    if (e.target.files && e.target.files.length > 0) {
      validateAndSetFile(e.target.files[0]);
    }
  };

  const handleReset = () => {
    setSelectedFile(null);
    setGroundTruthFile(null);
    setGroundTruthError(null);
    setError(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    if (fileInputRef.current) fileInputRef.current.value = '';
    if (groundTruthInputRef.current) groundTruthInputRef.current.value = '';
  };

  const handleSubmit = () => {
    if (!selectedFile || disabled) return;
    onStartAnalysis(selectedFile, groundTruthFile ?? undefined);
  };

  const handleGroundTruthChange = (e: React.ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    if (!file) return;

    if (!file.name.toLowerCase().endsWith('.txt')) {
      setGroundTruthFile(null);
      setGroundTruthError('Ground-truth file must be a .txt file.');
    } else if (file.size === 0) {
      setGroundTruthFile(null);
      setGroundTruthError('Ground-truth file is empty.');
    } else if (file.size > MAX_GROUND_TRUTH_SIZE_BYTES) {
      setGroundTruthFile(null);
      setGroundTruthError('Ground-truth file exceeds the 10 MB limit.');
    } else {
      setGroundTruthFile(file);
      setGroundTruthError(null);
    }
  };

  const formatFileSize = (bytes: number): string => {
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
    if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(2)} MB`;
    return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
  };

  return (
    <div className="space-y-6">
      {/* Intro hero card */}
      <div className="bg-navy-900/60 border border-navy-800 rounded-2xl p-6 sm:p-8 backdrop-blur-sm relative overflow-hidden">
        <div className="absolute -right-20 -top-20 w-80 h-80 bg-cyan-500/5 rounded-full blur-3xl pointer-events-none" />
        <div className="max-w-3xl">
          <div className="inline-flex items-center gap-2 px-3 py-1 rounded-full bg-cyan-950/60 border border-cyan-500/30 text-cyan-400 text-xs font-medium mb-4">
            <ShieldCheck className="w-3.5 h-3.5" />
            <span>UBFC-rPPG Calibrated Pipeline</span>
          </div>
          <h1 className="text-2xl sm:text-3xl font-bold tracking-tight text-slate-100">
            Contactless Heart Rate Estimation
          </h1>
          <p className="mt-2 text-sm sm:text-base text-slate-300 leading-relaxed">
            PulseVision extracts microscopic, pulse-synchronized color variations from facial video. 
            Using MediaPipe facial landmark tracking, 5×5 spatial ROI decomposition, BT.601 YUV Spatio-Temporal Maps (STMaps), 
            and a trained CNN–BiLSTM–Attention architecture, it estimates instantaneous heart rate in beats per minute (BPM).
          </p>
        </div>
      </div>

      {/* Upload Box */}
      <div className="bg-navy-900 border border-navy-800 rounded-2xl p-6 sm:p-8">
        <h2 className="text-base font-semibold text-slate-200 mb-4 flex items-center gap-2">
          <Film className="w-4 h-4 text-cyan-400" />
          <span>Upload Facial Video for Analysis</span>
        </h2>

        {!selectedFile ? (
          <div
            onDragOver={handleDragOver}
            onDragLeave={handleDragLeave}
            onDrop={handleDrop}
            className={`border-2 border-dashed rounded-xl p-8 sm:p-12 text-center transition-all ${
              isDragOver
                ? 'border-cyan-400 bg-cyan-950/20 shadow-lg shadow-cyan-950/40'
                : 'border-navy-750 hover:border-slate-600 bg-navy-950/40'
            } ${disabled ? 'opacity-50 cursor-not-allowed' : 'cursor-pointer'}`}
            onClick={() => !disabled && fileInputRef.current?.click()}
          >
            <input
              id={fileInputId}
              ref={fileInputRef}
              type="file"
              accept=".avi,.mp4,.mov,.mkv,.webm"
              onChange={handleFileChange}
              disabled={disabled}
              className="hidden"
            />

            <div className="flex flex-col items-center justify-center space-y-4">
              <div className="w-16 h-16 rounded-2xl bg-navy-850 border border-cyan-500/20 flex items-center justify-center text-cyan-400 shadow-inner">
                <Upload className="w-8 h-8 text-cyan-400/90" />
              </div>
              <div>
                <p className="text-base font-medium text-slate-200">
                  <span className="text-cyan-400 hover:underline">Click to browse</span> or drag and drop video
                </p>
                <p className="text-xs text-slate-400 mt-1">
                  Supported containers: <span className="text-slate-300 font-mono">.AVI, .MP4, .MOV, .MKV, .WEBM</span> (Max 3 GB)
                </p>
              </div>
              <div className="text-[11px] text-slate-500 bg-navy-850/80 px-3 py-1.5 rounded-lg border border-navy-800">
                Tip: Frontal face with stable lighting and minimum 224 frames (~8 seconds) recommended
              </div>
            </div>
          </div>
        ) : (
          /* File Selected Card */
          <div className="space-y-4">
            <div className="p-4 sm:p-5 rounded-xl bg-navy-850 border border-cyan-500/30 flex flex-col sm:flex-row items-start sm:items-center justify-between gap-4">
              <div className="flex items-center gap-3 min-w-0">
                <div className="w-12 h-12 rounded-xl bg-cyan-950 border border-cyan-500/40 flex items-center justify-center text-cyan-400 shrink-0">
                  <FileVideo className="w-6 h-6" />
                </div>
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <p className="text-sm font-semibold text-slate-100 truncate" title={selectedFile.name}>
                      {selectedFile.name}
                    </p>
                    <span className="text-[10px] px-1.5 py-0.5 rounded uppercase font-mono font-medium bg-cyan-950/80 border border-cyan-500/40 text-cyan-300">
                      {selectedFile.name.split('.').pop()}
                    </span>
                  </div>
                  <p className="text-xs text-slate-400 font-mono mt-0.5">
                    {formatFileSize(selectedFile.size)} • Ready for processing
                  </p>
                </div>
              </div>

              <button
                onClick={handleReset}
                disabled={disabled}
                className="flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-xs font-medium text-slate-400 hover:text-slate-200 hover:bg-navy-800 transition-colors shrink-0"
              >
                <X className="w-4 h-4" />
                <span>Change video</span>
              </button>
            </div>

            {/* Video preview if available */}
            {previewUrl ? (
              <div className="rounded-xl overflow-hidden border border-navy-800 bg-black/60 max-h-72 flex items-center justify-center">
                <video
                  src={previewUrl}
                  controls
                  className="max-h-72 w-auto mx-auto object-contain"
                />
              </div>
            ) : (
              <div className="p-3.5 rounded-lg bg-navy-850/60 border border-navy-800 text-xs text-slate-400 flex items-center gap-2">
                <Video className="w-4 h-4 text-cyan-400 shrink-0" />
                <span>
                  Video container <span className="font-mono text-slate-300">.{selectedFile.name.split('.').pop()?.toUpperCase()}</span> will be directly decoded frame-by-frame on the server by OpenCV.
                </span>
              </div>
            )}

            <div className="p-4 rounded-xl bg-navy-950/50 border border-navy-800">
              <div className="flex flex-col sm:flex-row sm:items-center justify-between gap-3">
                <div>
                  <p className="text-xs font-semibold text-slate-200 flex items-center gap-2">
                    <FileText className="w-4 h-4 text-cyan-400" />
                    Ground-truth file <span className="text-slate-500 font-normal">(optional)</span>
                  </p>
                  <p className="text-[11px] text-slate-400 mt-1">
                    Add the matching UBFC ground_truth.txt to show expected BPM and error metrics.
                  </p>
                </div>
                <input
                  ref={groundTruthInputRef}
                  type="file"
                  accept=".txt,text/plain"
                  onChange={handleGroundTruthChange}
                  disabled={disabled}
                  className="hidden"
                />
                <button
                  type="button"
                  onClick={() => groundTruthInputRef.current?.click()}
                  disabled={disabled}
                  className="px-3 py-2 rounded-lg border border-navy-750 text-xs font-medium text-cyan-300 hover:bg-navy-800 transition-colors disabled:opacity-50"
                >
                  {groundTruthFile ? 'Change .txt file' : 'Choose .txt file'}
                </button>
              </div>
              {groundTruthFile && (
                <p className="mt-2 text-[11px] text-emerald-300 font-mono">
                  Selected: {groundTruthFile.name} ({formatFileSize(groundTruthFile.size)})
                </p>
              )}
              {groundTruthError && (
                <p className="mt-2 text-[11px] text-rose-300">{groundTruthError}</p>
              )}
            </div>

            {/* Action buttons */}
            <div className="flex items-center justify-end gap-3 pt-2">
              <button
                type="button"
                onClick={handleReset}
                disabled={disabled}
                className="px-4 py-2.5 rounded-xl border border-navy-750 text-sm font-medium text-slate-300 hover:bg-navy-800 transition-colors"
              >
                Cancel
              </button>
              <button
                type="button"
                onClick={handleSubmit}
                disabled={disabled}
                className="flex items-center gap-2 px-6 py-2.5 rounded-xl bg-gradient-to-r from-cyan-500 to-blue-600 text-sm font-semibold text-white shadow-lg shadow-cyan-950/50 hover:from-cyan-400 hover:to-blue-500 transition-all disabled:opacity-50 disabled:cursor-not-allowed"
              >
                <span>Analyze Video</span>
                <ArrowRight className="w-4 h-4" />
              </button>
            </div>
          </div>
        )}

        {/* Error message */}
        {error && (
          <div className="mt-4 p-4 rounded-xl bg-rose-950/60 border border-rose-500/40 text-rose-300 text-sm flex items-start gap-3">
            <AlertCircle className="w-5 h-5 shrink-0 text-rose-400 mt-0.5" />
            <div>
              <p className="font-medium">File Validation Error</p>
              <p className="text-xs text-rose-300/90 mt-0.5">{error}</p>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
