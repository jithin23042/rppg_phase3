"""
test_api.py
-----------
Pytest test suite for FastAPI backend endpoints.
"""

import io
import pytest
from pathlib import Path
from fastapi.testclient import TestClient

from web.backend.app import app
from web.backend.job_manager import JobManager, JobStatus

client = TestClient(app)
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


def test_health_endpoint():
    """Verify GET /api/health returns 200 and model status."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["model_available"] is True


def test_upload_invalid_extension():
    """Verify uploading a non-video file returns 400."""
    fake_file = io.BytesIO(b"not a video")
    res = client.post(
        "/api/upload",
        files={"file": ("test.txt", fake_file, "text/plain")},
    )
    assert res.status_code == 400
    assert "Unsupported file type" in res.json()["detail"]


def test_upload_valid_video():
    """Verify uploading a video returns 200 and a valid job_id."""
    video_path = PROJECT_ROOT / "data" / "raw" / "subject1" / "vid.avi"
    with open(video_path, "rb") as f:
        file_bytes = f.read(1024 * 1024)  # 1MB chunk for quick test
        res = client.post(
            "/api/upload",
            files={"file": ("sample.avi", io.BytesIO(file_bytes), "video/x-msvideo")},
        )
    assert res.status_code == 200
    data = res.json()
    assert "job_id" in data
    assert data["filename"] == "sample.avi"


def test_result_not_found():
    """Verify GET /api/result with invalid job_id returns 404."""
    res = client.get("/api/result/non_existent_job_123")
    assert res.status_code == 404
