"""
app.py
------
FastAPI application for the rPPG web demonstration system.

Provides REST + SSE endpoints for video upload, pipeline execution,
progress monitoring, and result retrieval.
"""

from __future__ import annotations

import asyncio
import json
import mimetypes
import shutil
import threading
import uuid
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from web.backend.job_manager import JobManager, JobStatus
from web.backend.pipeline_runner import run_pipeline, CHECKPOINT_PATH

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).parent.parent.parent.resolve()
RUNTIME_DIR = PROJECT_ROOT / "runtime"
UPLOAD_DIR = RUNTIME_DIR / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

ALLOWED_EXTENSIONS = {".avi", ".mp4", ".mov", ".mkv", ".webm"}
# MAX_FILE_SIZE = 500 * 1024 * 1024  # 500 MB
MAX_GROUND_TRUTH_SIZE = 10 * 1024 * 1024  # 10 MB
MAX_FILE_SIZE = 3 * 1024 * 1024 * 1024  # 3 GB
# ---------------------------------------------------------------------------
# App & Manager
# ---------------------------------------------------------------------------

app = FastAPI(
    title="rPPG Heart Rate Estimation",
    description="Contactless heart rate estimation using remote photoplethysmography",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)

manager = JobManager(RUNTIME_DIR)


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/api/health")
async def health():
    """Health check with model and system status."""
    model_exists = CHECKPOINT_PATH.exists()
    return {
        "status": "healthy",
        "model_available": model_exists,
        "model_path": CHECKPOINT_PATH.name if model_exists else None,
        "project_root": str(PROJECT_ROOT),
    }


# ---------------------------------------------------------------------------
# Upload
# ---------------------------------------------------------------------------

@app.post("/api/upload")
async def upload_video(
    file: UploadFile = File(...),
    ground_truth: Optional[UploadFile] = File(None),
):
    """Upload a video file and create a job for analysis."""
    if not file.filename:
        raise HTTPException(400, "No filename provided")

    ext = Path(file.filename).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            f"Unsupported file type: {ext}. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
        )

    ground_truth_content = None
    if ground_truth is not None:
        if not ground_truth.filename:
            raise HTTPException(400, "No ground-truth filename provided")
        if Path(ground_truth.filename).suffix.lower() != ".txt":
            raise HTTPException(400, "Ground-truth file must be a .txt file")

        ground_truth_content = await ground_truth.read(MAX_GROUND_TRUTH_SIZE + 1)
        if len(ground_truth_content) > MAX_GROUND_TRUTH_SIZE:
            raise HTTPException(413, "Ground-truth file too large (max 10MB)")
        if not ground_truth_content.strip():
            raise HTTPException(400, "Ground-truth file is empty")

    # Generate unique filename
    unique_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    upload_path = UPLOAD_DIR / unique_name

    # Stream to disk with size check
    total_size = 0
    with open(upload_path, "wb") as f:
        while chunk := await file.read(1024 * 1024):
            total_size += len(chunk)
            if total_size > MAX_FILE_SIZE:
                upload_path.unlink(missing_ok=True)
                raise HTTPException(413, "File too large (max 3GB)")
            f.write(chunk)

    if ground_truth_content is not None:
        ground_truth_path = upload_path.with_name(
            f"{upload_path.name}.ground_truth.txt"
        )
        ground_truth_path.write_bytes(ground_truth_content)

    # Create job
    job_id = manager.create_job(file.filename, str(upload_path))
    manager.add_log(job_id, f"Video uploaded: {file.filename} ({total_size / 1024 / 1024:.1f} MB)")
    if ground_truth is not None:
        manager.add_log(job_id, f"Ground truth uploaded: {ground_truth.filename}")

    return {
        "job_id": job_id,
        "filename": file.filename,
        "size_bytes": total_size,
        "ground_truth_filename": ground_truth.filename if ground_truth else None,
    }


# ---------------------------------------------------------------------------
# Analyze
# ---------------------------------------------------------------------------

@app.post("/api/analyze/{job_id}")
async def start_analysis(job_id: str):
    """Start pipeline analysis for a given job in a background thread."""
    job = manager.get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    if job.status != JobStatus.QUEUED:
        raise HTTPException(400, f"Job is already {job.status.value}")

    # Launch pipeline in background thread
    thread = threading.Thread(
        target=run_pipeline,
        args=(job_id, manager),
        daemon=True,
    )
    thread.start()

    return {"job_id": job_id, "status": "started"}


# ---------------------------------------------------------------------------
# Status (SSE)
# ---------------------------------------------------------------------------

@app.get("/api/status/{job_id}")
async def job_status_stream(job_id: str):
    """Server-Sent Events stream for real-time progress updates."""
    job = manager.get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    async def event_generator():
        last_data = ""
        while True:
            status_dict = manager.get_status_dict(job_id)
            if status_dict is None:
                break

            data = json.dumps(status_dict)
            if data != last_data:
                yield f"data: {data}\n\n"
                last_data = data

            # Stop streaming if terminal state
            if status_dict["status"] in ("completed", "failed", "cancelled"):
                # Send one final event
                yield f"data: {data}\n\n"
                break

            await asyncio.sleep(0.5)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ---------------------------------------------------------------------------
# Result
# ---------------------------------------------------------------------------

@app.get("/api/result/{job_id}")
async def get_result(job_id: str):
    """Get final analysis result for a completed job."""
    job = manager.get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    if job.status == JobStatus.PROCESSING:
        return JSONResponse(
            {"status": "processing", "message": "Analysis still in progress"},
            status_code=202,
        )

    if job.status == JobStatus.FAILED:
        return JSONResponse(
            {"status": "failed", "error": job.error},
            status_code=500,
        )

    if job.result is None:
        raise HTTPException(500, "No result available")

    return {
        "status": "completed",
        "job_id": job_id,
        "video_info": job.video_info,
        "result": job.result,
        "elapsed_seconds": round(job.elapsed_seconds, 1),
        "logs": [
            {"timestamp": l.timestamp, "message": l.message, "level": l.level}
            for l in job.logs
        ],
    }


# ---------------------------------------------------------------------------
# Output files
# ---------------------------------------------------------------------------

@app.get("/api/output/{job_id}/{subdir}/{filename}")
async def get_output_file(job_id: str, subdir: str, filename: str):
    """Serve a generated output file (image, CSV, etc.)."""
    job = manager.get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    file_path = Path(job.output_dir) / subdir / filename
    if not file_path.exists():
        raise HTTPException(404, f"File not found: {subdir}/{filename}")

    # Security: ensure path is within job directory
    try:
        file_path.resolve().relative_to(Path(job.output_dir).resolve())
    except ValueError:
        raise HTTPException(403, "Access denied")

    mt = mimetypes.guess_type(str(file_path))[0] or "application/octet-stream"
    return FileResponse(file_path, media_type=mt)


@app.get("/api/outputs/{job_id}")
async def list_outputs(job_id: str):
    """List all generated output files for a job."""
    job = manager.get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    out_dir = Path(job.output_dir)
    if not out_dir.exists():
        return {"files": []}

    files = []
    for f in out_dir.rglob("*"):
        if f.is_file():
            rel = f.relative_to(out_dir)
            files.append({
                "path": str(rel).replace("\\", "/"),
                "size_bytes": f.stat().st_size,
                "subdir": str(rel.parent).replace("\\", "/"),
                "name": f.name,
            })

    return {"files": files}


# ---------------------------------------------------------------------------
# Download ZIP
# ---------------------------------------------------------------------------

@app.get("/api/download/{job_id}")
async def download_results(job_id: str):
    """Download all analysis outputs as a ZIP file."""
    job = manager.get_job(job_id)
    if not job:
        raise HTTPException(404, f"Job not found: {job_id}")

    if job.status != JobStatus.COMPLETED:
        raise HTTPException(400, "Job has not completed yet")

    out_dir = Path(job.output_dir)
    zip_path = out_dir.parent / f"{job_id}_results"

    # shutil.make_archive adds .zip extension
    archive_path = shutil.make_archive(str(zip_path), "zip", str(out_dir))

    return FileResponse(
        archive_path,
        media_type="application/zip",
        filename=f"{job_id}_results.zip",
    )


# ---------------------------------------------------------------------------
# Run
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    print(f"Starting rPPG Web API at http://localhost:8000")
    print(f"Project root: {PROJECT_ROOT}")
    print(f"Model checkpoint: {'FOUND' if CHECKPOINT_PATH.exists() else 'MISSING'}")

    uvicorn.run(
        "web.backend.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        reload_dirs=[str(PROJECT_ROOT / "web")],
    )
