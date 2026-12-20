/**
 * PulseVision API Service Client
 * Handles communication with the FastAPI backend
 */

import {
  HealthResponse,
  UploadResponse,
  UploadProgressInfo,
  AnalyzeResponse,
  JobStatusResponse,
  FullResultResponse,
  OutputFilesResponse,
  DeleteJobResponse,
  CleanupResponse,
} from '../types/api';

const RAW_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';
// Strip trailing slash if present
export const API_BASE_URL = RAW_BASE_URL.replace(/\/+$/, '');

export class ApiError extends Error {
  status: number;
  detail?: string;

  constructor(status: number, message: string, detail?: string) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
    this.detail = detail;
  }
}

/**
 * Health check endpoint
 */
export async function fetchHealth(): Promise<HealthResponse> {
  const response = await fetch(`${API_BASE_URL}/api/health`, {
    headers: { Accept: 'application/json' },
  });
  if (!response.ok) {
    throw new ApiError(response.status, `Health check failed with HTTP ${response.status}`);
  }
  return response.json();
}

/**
 * Upload video file up to 3 GB with streaming progress, speed, ETA, and cancellation support
 */
export async function uploadVideo(
  file: File,
  onProgress?: (info: UploadProgressInfo) => void,
  abortSignal?: AbortSignal,
  groundTruthFile?: File
): Promise<UploadResponse> {
  return new Promise((resolve, reject) => {
    const xhr = new XMLHttpRequest();
    const formData = new FormData();
    formData.append('file', file, file.name);
    if (groundTruthFile) {
      formData.append('ground_truth', groundTruthFile, groundTruthFile.name);
    }

    xhr.open('POST', `${API_BASE_URL}/api/upload`);
    xhr.responseType = 'json';

    const startTime = performance.now();
    let lastTime = startTime;
    let lastLoaded = 0;
    let smoothedSpeed = 0;

    if (xhr.upload && onProgress) {
      xhr.upload.onprogress = (event) => {
        if (event.lengthComputable) {
          const now = performance.now();
          const timeDeltaSec = (now - lastTime) / 1000;

          if (timeDeltaSec >= 0.15 || event.loaded === event.total) {
            const bytesDelta = event.loaded - lastLoaded;
            const currentSpeed = timeDeltaSec > 0 ? bytesDelta / timeDeltaSec : 0;
            smoothedSpeed = smoothedSpeed === 0 ? currentSpeed : smoothedSpeed * 0.7 + currentSpeed * 0.3;
            lastTime = now;
            lastLoaded = event.loaded;
          }

          const remainingBytes = Math.max(0, event.total - event.loaded);
          const speed = smoothedSpeed > 0 ? smoothedSpeed : event.loaded / Math.max(0.1, (now - startTime) / 1000);
          const etaSec = speed > 0 ? Math.round(remainingBytes / speed) : 0;
          const percent = Math.min(100, Math.round((event.loaded / event.total) * 100));

          onProgress({
            percent,
            loadedBytes: event.loaded,
            totalBytes: event.total,
            speedBytesPerSec: Math.round(speed),
            estimatedRemainingSec: etaSec,
            isComplete: event.loaded >= event.total,
          });
        }
      };
    }

    if (abortSignal) {
      abortSignal.addEventListener('abort', () => {
        xhr.abort();
        reject(new ApiError(0, 'Upload cancelled by user', 'Upload cancelled'));
      });
    }

    xhr.onabort = () => {
      reject(new ApiError(0, 'Upload cancelled by user', 'Upload cancelled'));
    };

    xhr.onload = () => {
      if (xhr.status >= 200 && xhr.status < 300) {
        resolve(xhr.response as UploadResponse);
      } else {
        let detail = xhr.response?.detail || xhr.statusText || 'Upload failed';
        if (xhr.status === 413) {
          detail = detail || 'File exceeds maximum upload limit of 3 GB';
        }
        reject(new ApiError(xhr.status, `Upload error: ${detail}`, detail));
      }
    };

    xhr.onerror = () => {
      reject(new ApiError(0, 'Network error during video upload. Please check your connection.'));
    };

    xhr.send(formData);
  });
}

/**
 * Start pipeline analysis
 */
export async function startAnalysis(jobId: string): Promise<AnalyzeResponse> {
  const response = await fetch(`${API_BASE_URL}/api/analyze/${encodeURIComponent(jobId)}`, {
    method: 'POST',
    headers: { Accept: 'application/json' },
  });

  if (!response.ok) {
    let detail = '';
    try {
      const errJson = await response.json();
      detail = errJson.detail || '';
    } catch {
      detail = response.statusText;
    }
    throw new ApiError(response.status, `Failed to start analysis: ${detail}`, detail);
  }

  return response.json();
}

/**
 * Subscribe to SSE status stream with automatic fallback polling
 */
export function subscribeJobStatus(
  jobId: string,
  onMessage: (status: JobStatusResponse) => void,
  onError: (error: Error) => void
): () => void {
  let isClosed = false;
  let eventSource: EventSource | null = null;
  let pollInterval: ReturnType<typeof setInterval> | null = null;

  // Poll fallback function if SSE disconnects
  const pollFallback = async () => {
    if (isClosed) return;
    try {
      const res = await fetch(`${API_BASE_URL}/api/result/${encodeURIComponent(jobId)}`);
      if (res.status === 200 || res.status === 202 || res.status === 500) {
        // synthesize status or check if terminal
        if (res.status === 200) {
          const data: FullResultResponse = await res.json();
          onMessage({
            job_id: jobId,
            status: 'completed',
            stage: 'Result Generation',
            stage_number: 10,
            total_stages: 10,
            progress: 100,
            frames_processed: data.video_info?.total_frames || 0,
            total_frames: data.video_info?.total_frames || 0,
            elapsed_seconds: data.elapsed_seconds || 0,
            video_filename: '',
            error: null,
            logs: data.logs || [],
          });
          close();
        } else if (res.status === 500) {
          const data = await res.json();
          onMessage({
            job_id: jobId,
            status: 'failed',
            stage: 'Failed',
            stage_number: 0,
            total_stages: 10,
            progress: 0,
            frames_processed: 0,
            total_frames: 0,
            elapsed_seconds: 0,
            video_filename: '',
            error: data.error || 'Pipeline execution failed',
            logs: [],
          });
          close();
        }
      }
    } catch {
      // Continue polling
    }
  };

  try {
    const sseUrl = `${API_BASE_URL}/api/status/${encodeURIComponent(jobId)}`;
    eventSource = new EventSource(sseUrl);

    eventSource.onmessage = (event) => {
      if (isClosed) return;
      try {
        const data: JobStatusResponse = JSON.parse(event.data);
        onMessage(data);

        if (['completed', 'failed', 'cancelled'].includes(data.status)) {
          close();
        }
      } catch (e) {
        console.error('Error parsing SSE event data:', e);
      }
    };

    eventSource.onerror = (err) => {
      console.warn('SSE connection interrupted, using poll fallback:', err);
      if (eventSource) {
        eventSource.close();
        eventSource = null;
      }
      if (!pollInterval && !isClosed) {
        pollInterval = setInterval(pollFallback, 2000);
        pollFallback();
      }
    };
  } catch (err) {
    onError(err instanceof Error ? err : new Error(String(err)));
    pollInterval = setInterval(pollFallback, 2000);
    pollFallback();
  }

  const close = () => {
    isClosed = true;
    if (eventSource) {
      eventSource.close();
      eventSource = null;
    }
    if (pollInterval) {
      clearInterval(pollInterval);
      pollInterval = null;
    }
  };

  return close;
}

/**
 * Fetch final completed analysis result
 */
export async function fetchResult(jobId: string): Promise<FullResultResponse> {
  const response = await fetch(`${API_BASE_URL}/api/result/${encodeURIComponent(jobId)}`, {
    headers: { Accept: 'application/json' },
  });

  const data = await response.json();
  if (response.status === 202) {
    return { status: 'processing', jobId, elapsed_seconds: 0, ...data };
  }
  if (response.status === 500) {
    throw new ApiError(500, data.error || 'Job failed', data.error);
  }
  if (!response.ok) {
    throw new ApiError(response.status, data.detail || `Request failed with ${response.status}`);
  }

  return data;
}

/**
 * List output files generated for a job
 */
export async function fetchOutputs(jobId: string): Promise<OutputFilesResponse> {
  const response = await fetch(`${API_BASE_URL}/api/outputs/${encodeURIComponent(jobId)}`, {
    headers: { Accept: 'application/json' },
  });

  if (!response.ok) {
    throw new ApiError(response.status, `Failed to list outputs: ${response.statusText}`);
  }

  return response.json();
}

/**
 * Build URL to view/fetch a specific output file artifact
 */
export function getOutputFileUrl(jobId: string, subdir: string, filename: string): string {
  return `${API_BASE_URL}/api/output/${encodeURIComponent(jobId)}/${encodeURIComponent(subdir)}/${encodeURIComponent(filename)}`;
}

/**
 * Build URL to download all job results as a ZIP archive
 */
export function getDownloadZipUrl(jobId: string): string {
  return `${API_BASE_URL}/api/download/${encodeURIComponent(jobId)}`;
}

/**
 * Delete a job and its associated runtime files
 */
export async function deleteJob(jobId: string): Promise<DeleteJobResponse> {
  const response = await fetch(`${API_BASE_URL}/api/job/${encodeURIComponent(jobId)}`, {
    method: 'DELETE',
    headers: { Accept: 'application/json' },
  });

  if (!response.ok) {
    let detail = '';
    try {
      const errJson = await response.json();
      detail = errJson.detail || '';
    } catch {
      detail = response.statusText;
    }
    throw new ApiError(response.status, `Failed to delete job: ${detail}`, detail);
  }

  return response.json();
}

/**
 * Trigger cleanup of older jobs
 */
export async function triggerCleanup(maxAgeHours: number = 24): Promise<CleanupResponse> {
  const response = await fetch(`${API_BASE_URL}/api/cleanup?max_age_hours=${maxAgeHours}`, {
    method: 'POST',
    headers: { Accept: 'application/json' },
  });

  if (!response.ok) {
    let detail = '';
    try {
      const errJson = await response.json();
      detail = errJson.detail || '';
    } catch {
      detail = response.statusText;
    }
    throw new ApiError(response.status, `Failed to run cleanup: ${detail}`, detail);
  }

  return response.json();
}
