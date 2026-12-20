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
import json
import csv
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
        self._load_jobs()

    def _state_path(self, job: JobState) -> Path:
        return Path(job.output_dir) / "state.json"

    def _save_job(self, job: JobState) -> None:
        state_path = self._state_path(job)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        data = {
            "job_id": job.job_id,
            "status": job.status.value,
            "video_filename": job.video_filename,
            "video_path": job.video_path,
            "output_dir": job.output_dir,
            "stage": job.stage,
            "stage_number": job.stage_number,
            "total_stages": job.total_stages,
            "progress": job.progress,
            "frames_processed": job.frames_processed,
            "total_frames": job.total_frames,
            "start_time": job.start_time,
            "end_time": job.end_time,
            "logs": [
                {"timestamp": log.timestamp, "message": log.message, "level": log.level}
                for log in job.logs
            ],
            "result": job.result,
            "error": job.error,
            "video_info": job.video_info,
        }
        temporary_path = state_path.with_suffix(".json.tmp")
        temporary_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        temporary_path.replace(state_path)

    def _recover_job_from_disk(self, job_dir: Path) -> None:
        csv_path = job_dir / "evaluation" / "prediction_results.csv"
        if not csv_path.exists():
            return

        predictions = []
        try:
            with csv_path.open("r", newline="", encoding="utf-8") as handle:
                for row in csv.DictReader(handle):
                    if row.get("Prediction"):
                        predictions.append(float(row["Prediction"]))
        except (OSError, ValueError):
            return

        if not predictions:
            return

        stmap_count = len(list((job_dir / "stmaps").glob("*.npy"))) if (job_dir / "stmaps").exists() else 0
        avg_bpm = sum(predictions) / len(predictions)
        job_id = job_dir.name
        job = JobState(
            job_id=job_id,
            status=JobStatus.COMPLETED,
            video_filename=f"{job_id}.avi",
            video_path="",
            output_dir=str(job_dir),
            stage="Result Generation",
            stage_number=10,
            progress=100,
            frames_processed=0,
            total_frames=0,
            end_time=job_dir.stat().st_mtime,
            result={
                "estimated_bpm": round(avg_bpm, 2),
                "neural_bpm": round(avg_bpm, 2),
                "selected_bpm": round(avg_bpm, 2),
                "selected_estimator": "neural",
                "predictions_per_window": [round(value, 2) for value in predictions],
                "num_windows": len(predictions),
                "total_frames_processed": 0,
                "faces_detected": 0,
                "faces_failed": 0,
                "stmaps_generated": stmap_count,
                "processing_time_sec": 0,
                "model_info": {
                    "parameters": 0,
                    "epoch": "N/A",
                    "framework": "PyTorch",
                    "architecture": "CNN → BiLSTM → Attention → Regression",
                    "checkpoint": "best_model.pth",
                },
                "ground_truth": None,
                "metrics": None,
                "has_ground_truth": False,
                "signal_data": {"raw": [], "wavelet": []},
                "attention_weights": [],
            },
        )
        self._jobs[job_id] = job
        self._save_job(job)

    def _load_jobs(self) -> None:
        jobs_dir = self._runtime_dir / "jobs"
        if not jobs_dir.exists():
            return
        for job_dir in jobs_dir.iterdir():
            if not job_dir.is_dir():
                continue
            state_path = job_dir / "state.json"
            if not state_path.exists():
                self._recover_job_from_disk(job_dir)
                continue
            try:
                data = json.loads(state_path.read_text(encoding="utf-8"))
                job = JobState(
                    job_id=data["job_id"],
                    status=JobStatus(data.get("status", "queued")),
                    video_filename=data.get("video_filename", ""),
                    video_path=data.get("video_path", ""),
                    output_dir=data.get("output_dir", str(state_path.parent)),
                    stage=data.get("stage", ""),
                    stage_number=data.get("stage_number", 0),
                    total_stages=data.get("total_stages", TOTAL_STAGES),
                    progress=data.get("progress", 0),
                    frames_processed=data.get("frames_processed", 0),
                    total_frames=data.get("total_frames", 0),
                    start_time=data.get("start_time"),
                    end_time=data.get("end_time"),
                    logs=[
                        LogEntry(
                            timestamp=entry.get("timestamp", ""),
                            message=entry.get("message", ""),
                            level=entry.get("level", "info"),
                        )
                        for entry in data.get("logs", [])
                    ],
                    result=data.get("result"),
                    error=data.get("error"),
                    video_info=data.get("video_info"),
                )
                self._jobs[job.job_id] = job
            except (OSError, json.JSONDecodeError, KeyError, ValueError):
                continue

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
            self._save_job(self._jobs[job_id])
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
                self._save_job(job)

    def add_log(
        self, job_id: str, message: str, level: str = "info"
    ) -> None:
        ts = datetime.now().strftime("%H:%M:%S")
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.logs.append(LogEntry(timestamp=ts, message=message, level=level))
                self._save_job(job)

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
                self._save_job(job)

    def set_result(self, job_id: str, result: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.result = result
                self._save_job(job)

    def set_error(self, job_id: str, error: str) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.error = error
                self._save_job(job)

    def set_video_info(self, job_id: str, info: Dict[str, Any]) -> None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.video_info = info
                self._save_job(job)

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
