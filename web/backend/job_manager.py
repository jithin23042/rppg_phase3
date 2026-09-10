"""
job_manager.py
--------------
Thread-safe in-memory job state management for the rPPG web API.

Each analysis job tracks its lifecycle from upload through pipeline
execution to final result delivery.
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional


class JobStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


STAGE_NAMES = [
    "Video Loading",
    "Face Detection & Alignment",
    "STMap Generation",
    "Signal Extraction",
    "Wavelet Denoising",
    "CNN Feature Extraction",
    "BiLSTM Temporal Learning",
    "Attention Mechanism",
    "Heart Rate Regression",
    "Result Generation",
]

TOTAL_STAGES = len(STAGE_NAMES)


@dataclass
class LogEntry:
    timestamp: str
    message: str
    level: str = "info"


@dataclass
class JobState:
    job_id: str
    status: JobStatus = JobStatus.QUEUED
    video_filename: str = ""
    video_path: str = ""
    output_dir: str = ""

    # Progress
    stage: str = ""
    stage_number: int = 0
    total_stages: int = TOTAL_STAGES
    progress: int = 0
    frames_processed: int = 0
    total_frames: int = 0

    # Timing
    start_time: Optional[float] = None
    end_time: Optional[float] = None

    # Logs
    logs: List[LogEntry] = field(default_factory=list)

    # Result
    result: Optional[Dict[str, Any]] = None
    error: Optional[str] = None

    # Video metadata
    video_info: Optional[Dict[str, Any]] = None

    @property
    def elapsed_seconds(self) -> float:
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time


class JobManager:
    """Thread-safe manager for analysis job states."""

    def __init__(self, runtime_dir: Path):
        self._jobs: Dict[str, JobState] = {}
        self._lock = threading.Lock()
        self._runtime_dir = runtime_dir
        self._runtime_dir.mkdir(parents=True, exist_ok=True)

    def create_job(self, video_filename: str, video_path: str) -> str:
        """Create a new job and return its ID."""
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        short_id = uuid.uuid4().hex[:6]
        job_id = f"job_{ts}_{short_id}"

        output_dir = self._runtime_dir / "jobs" / job_id
        output_dir.mkdir(parents=True, exist_ok=True)

        with self._lock:
            self._jobs[job_id] = JobState(
                job_id=job_id,
                video_filename=video_filename,
                video_path=video_path,
                output_dir=str(output_dir),
            )
        return job_id

    def get_job(self, job_id: str) -> Optional[JobState]:
        with self._lock:
            return self._jobs.get(job_id)

    def update_stage(
        self,
        job_id: str,
        stage_number: int,
        stage_name: str,
        progress: int = 0,
        frames_processed: int = 0,
        total_frames: int = 0,
    ) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.stage = stage_name
                job.stage_number = stage_number
                job.progress = progress
                job.frames_processed = frames_processed
                job.total_frames = total_frames

    def add_log(
        self, job_id: str, message: str, level: str = "info"
    ) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.logs.append(LogEntry(timestamp=ts, message=message, level=level))

    def set_status(self, job_id: str, status: JobStatus) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.status = status
                if status == JobStatus.PROCESSING and job.start_time is None:
                    job.start_time = time.time()
                if status in (
                    JobStatus.COMPLETED,
                    JobStatus.FAILED,
                    JobStatus.CANCELLED,
                ):
                    job.end_time = time.time()

    def set_result(self, job_id: str, result: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.result = result

    def set_error(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.error = error

    def set_video_info(self, job_id: str, info: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.video_info = info

    def get_status_dict(self, job_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._jobs.get(job_id)
            if not job:
                return None
            return {
                "job_id": job.job_id,
                "status": job.status.value,
                "stage": job.stage,
                "stage_number": job.stage_number,
                "total_stages": job.total_stages,
                "progress": job.progress,
                "frames_processed": job.frames_processed,
                "total_frames": job.total_frames,
                "elapsed_seconds": round(job.elapsed_seconds, 1),
                "video_filename": job.video_filename,
                "error": job.error,
                "logs": [
                    {"timestamp": l.timestamp, "message": l.message, "level": l.level}
                    for l in job.logs[-50:]
                ],
            }
