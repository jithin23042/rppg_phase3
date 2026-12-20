import React, { useState, useEffect, useRef } from 'react';
import { Navbar, NavTab } from './components/Navbar';
import { UploadSection } from './components/UploadSection';
import { UploadProgressCard } from './components/UploadProgressCard';
import { ProgressSection } from './components/ProgressSection';
import { ResultsSection } from './components/ResultsSection';
import { MethodologySection } from './components/MethodologySection';
import { uploadVideo, startAnalysis, subscribeJobStatus, fetchResult } from './services/api';
import { JobStatusResponse, FullResultResponse, UploadProgressInfo } from './types/api';
import { AlertCircle } from 'lucide-react';

export const App: React.FC = () => {
  const [activeTab, setActiveTab] = useState<NavTab>('analysis');
  const [isUploading, setIsUploading] = useState<boolean>(false);
  const [uploadProgress, setUploadProgress] = useState<UploadProgressInfo | null>(null);
  const [uploadingFile, setUploadingFile] = useState<{ name: string; size: number } | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [jobStatus, setJobStatus] = useState<JobStatusResponse | null>(null);
  const [resultData, setResultData] = useState<FullResultResponse | null>(null);
  const [globalError, setGlobalError] = useState<string | null>(null);

  const unsubscribeRef = useRef<(() => void) | null>(null);
  const uploadAbortRef = useRef<AbortController | null>(null);

  // Clean up SSE subscription and upload abort when component unmounts
  useEffect(() => {
    // Check if job_id is passed in URL query param to allow direct report viewing
    const params = new URLSearchParams(window.location.search);
    const urlJobId = params.get('job_id');
    if (urlJobId) {
      fetchResult(urlJobId)
        .then((data) => {
          if (data && data.status === 'completed') {
            setResultData(data);
            setActiveTab('results');
          }
        })
        .catch((err) => console.warn('Could not load job from URL query:', err));
    }

    return () => {
      if (unsubscribeRef.current) {
        unsubscribeRef.current();
        unsubscribeRef.current = null;
      }
      if (uploadAbortRef.current) {
        uploadAbortRef.current.abort();
        uploadAbortRef.current = null;
      }
    };
  }, []);

  const handleCancelUpload = () => {
    if (uploadAbortRef.current) {
      uploadAbortRef.current.abort();
      uploadAbortRef.current = null;
    }
    setIsUploading(false);
    setUploadingFile(null);
    setUploadProgress(null);
    setIsAnalyzing(false);
  };

  const handleStartAnalysis = async (file: File, groundTruthFile?: File) => {
    setGlobalError(null);
    setIsAnalyzing(true);
    setJobStatus(null);
    setResultData(null);

    const abortCtrl = new AbortController();
    uploadAbortRef.current = abortCtrl;
    setIsUploading(true);
    setUploadingFile({ name: file.name, size: file.size });
    setUploadProgress({
      percent: 0,
      loadedBytes: 0,
      totalBytes: file.size + (groundTruthFile?.size ?? 0),
      speedBytesPerSec: 0,
      estimatedRemainingSec: 0,
      isComplete: false,
    });

    try {
      // 1. Upload video to backend with real-time speed, ETA, and cancellation support
      const uploadRes = await uploadVideo(
        file,
        (info) => setUploadProgress(info),
        abortCtrl.signal,
        groundTruthFile
      );
      const jobId = uploadRes.job_id;

      setIsUploading(false);
      setUploadingFile(null);
      setUploadProgress(null);
      uploadAbortRef.current = null;

      // 2. Start background pipeline
      await startAnalysis(jobId);

      // 3. Subscribe to real-time SSE progress stream
      if (unsubscribeRef.current) {
        unsubscribeRef.current();
      }

      unsubscribeRef.current = subscribeJobStatus(
        jobId,
        async (updatedStatus) => {
          setJobStatus(updatedStatus);

          // When job completes, fetch the full final result
          if (updatedStatus.status === 'completed') {
            setIsAnalyzing(false);
            let lastError: unknown = null;
            for (let attempt = 0; attempt < 8; attempt += 1) {
              try {
                const fullResult = await fetchResult(jobId);
                setResultData(fullResult);
                setGlobalError(null);
                lastError = null;
                break;
              } catch (err) {
                lastError = err;
                if (err instanceof Error && 'status' in err && (err as { status?: number }).status !== 404) {
                  break;
                }
                await new Promise((resolve) => window.setTimeout(resolve, 500));
              }
            }
            if (lastError) {
              console.error('Failed to load final results:', lastError);
              setGlobalError(
                lastError instanceof Error
                  ? lastError.message
                  : 'Failed to retrieve results payload'
              );
            }
          } else if (updatedStatus.status === 'failed') {
            setIsAnalyzing(false);
          }
        },
        (error) => {
          console.warn('SSE subscription notice:', error);
        }
      );
    } catch (err) {
      setIsUploading(false);
      setUploadingFile(null);
      setUploadProgress(null);
      uploadAbortRef.current = null;
      setIsAnalyzing(false);
      const msg = err instanceof Error ? err.message : 'An error occurred starting video analysis';
      if (!msg.includes('cancelled')) {
        setGlobalError(msg);
      }
    }
  };

  const handleReset = () => {
    if (unsubscribeRef.current) {
      unsubscribeRef.current();
      unsubscribeRef.current = null;
    }
    if (uploadAbortRef.current) {
      uploadAbortRef.current.abort();
      uploadAbortRef.current = null;
    }
    setIsUploading(false);
    setUploadingFile(null);
    setUploadProgress(null);
    setIsAnalyzing(false);
    setJobStatus(null);
    setGlobalError(null);
    setActiveTab('analysis');
  };

  return (
    <div className="min-h-screen bg-navy-950 text-slate-100 flex flex-col">
      {/* Top Navigation */}
      <Navbar
        activeTab={activeTab}
        onTabChange={setActiveTab}
        hasResults={resultData !== null}
      />

      {/* Global Error Notice */}
      {globalError && (
        <div className="max-w-7xl mx-auto w-full px-4 sm:px-6 lg:px-8 mt-4">
          <div className="p-4 rounded-xl bg-rose-950/80 border border-rose-500/50 text-rose-200 text-xs sm:text-sm flex items-start gap-3">
            <AlertCircle className="w-5 h-5 text-rose-400 shrink-0 mt-0.5" />
            <div className="flex-1">
              <p className="font-semibold">Pipeline Notice</p>
              <p className="text-xs text-rose-300 mt-0.5">{globalError}</p>
            </div>
            <button
              onClick={() => setGlobalError(null)}
              className="text-xs text-rose-400 hover:text-rose-200 underline"
            >
              Dismiss
            </button>
          </div>
        </div>
      )}

      {/* Main Content Viewport */}
      <main className="flex-1 max-w-7xl w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 sm:py-8">
        {activeTab === 'analysis' && (
          <div>
            {isUploading && uploadingFile ? (
              <UploadProgressCard
                filename={uploadingFile.name}
                fileSizeBytes={uploadingFile.size}
                progress={uploadProgress}
                onCancel={handleCancelUpload}
              />
            ) : isAnalyzing || jobStatus ? (
              <ProgressSection
                status={jobStatus}
                onCancelOrReset={handleReset}
                onViewResults={() => setActiveTab('results')}
              />
            ) : (
              <UploadSection
                onStartAnalysis={handleStartAnalysis}
                disabled={isAnalyzing || isUploading}
              />
            )}
          </div>
        )}

        {activeTab === 'results' && (
          <ResultsSection
            resultData={resultData}
            onAnalyzeAnother={handleReset}
          />
        )}

        {activeTab === 'methodology' && <MethodologySection />}
      </main>

      {/* Footer */}
      <footer className="border-t border-navy-800/80 bg-navy-950/90 py-6 text-xs text-slate-500">
        <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8 flex flex-col sm:flex-row items-center justify-between gap-4">
          <div className="flex items-center gap-2">
            <div className="w-2 h-2 rounded-full bg-cyan-400" />
            <span className="font-medium text-slate-400">
              PulseVision — Contactless rPPG Heart Rate Estimation
            </span>
          </div>

          <div className="flex items-center gap-4 text-[11px] font-mono">
            <span>FastAPI + OpenCV + MediaPipe + PyTorch</span>
            <span>•</span>
            <span>UBFC-rPPG Dataset Standard</span>
          </div>
        </div>
      </footer>
    </div>
  );
};
