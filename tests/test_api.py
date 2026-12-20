"""
test_api.py
-----------
Pytest test suite for FastAPI backend endpoints.
"""

import io
import pytest
import numpy as np
from pathlib import Path
from fastapi.testclient import TestClient

from web.backend.app import app, manager
from web.backend.job_manager import JobManager, JobStatus
from web.backend.pipeline_runner import (
    _calculate_frequency_analysis,
    _detect_ground_truth,
)

client = TestClient(app)
PROJECT_ROOT = Path(__file__).parent.parent.resolve()


def test_upload_accepts_matching_ground_truth_file():
    response = client.post(
        "/api/upload",
        files=[
            ("file", ("sample.avi", b"video data", "video/x-msvideo")),
            ("ground_truth", ("ground_truth.txt", b"70 72 71", "text/plain")),
        ],
    )
    assert response.status_code == 200
    data = response.json()
    assert data["ground_truth_filename"] == "ground_truth.txt"

    job = manager.get_job(data["job_id"])
    assert job is not None
    video_path = Path(job.video_path)
    ground_truth_path = video_path.with_name(
        f"{video_path.name}.ground_truth.txt"
    )
    try:
        assert _detect_ground_truth(video_path) == ground_truth_path
        assert ground_truth_path.read_bytes() == b"70 72 71"
    finally:
        video_path.unlink(missing_ok=True)
        ground_truth_path.unlink(missing_ok=True)
        (Path(job.output_dir) / "state.json").unlink(missing_ok=True)
        Path(job.output_dir).rmdir()


def test_frequency_analysis_reports_synthetic_cardiac_peak():
    sampling_rate = 30.0
    seconds = np.arange(30 * 30) / sampling_rate
    signal = np.sin(2 * np.pi * 1.25 * seconds)

    result = _calculate_frequency_analysis(
        [signal[:450], signal[450:]],
        sampling_rate=sampling_rate,
        model_bpm=75.0,
    )

    assert result is not None
    assert result["dominant_frequency_hz"] == pytest.approx(1.25, abs=0.04)
    assert result["dominant_frequency_bpm"] == pytest.approx(75.0, abs=2.4)
    assert len(result["frequencies_hz"]) == len(result["power_spectrum"])
    assert max(result["power_spectrum"]) == pytest.approx(1.0)


@pytest.mark.parametrize(
    "origin",
    ["http://localhost:3000", "http://127.0.0.1:3000"],
)
def test_upload_cors_preflight_and_post(origin):
    preflight = client.options(
        "/api/upload",
        headers={
            "Origin": origin,
            "Access-Control-Request-Method": "POST",
            "Access-Control-Request-Headers": "content-type",
        },
    )
    assert preflight.status_code == 200
    assert preflight.headers["access-control-allow-origin"] == origin
    allowed_methods = preflight.headers["access-control-allow-methods"]
    assert "POST" in allowed_methods
    assert "OPTIONS" in allowed_methods
    assert "content-type" in preflight.headers["access-control-allow-headers"].lower()

    response = client.post(
        "/api/upload",
        headers={"Origin": origin},
        files={"file": ("sample.avi", b"video data", "video/x-msvideo")},
    )
    assert response.status_code == 200
    assert response.headers["access-control-allow-origin"] == origin

    job = manager.get_job(response.json()["job_id"])
    assert job is not None
    Path(job.video_path).unlink(missing_ok=True)
    (Path(job.output_dir) / "state.json").unlink(missing_ok=True)
    Path(job.output_dir).rmdir()


def test_health_endpoint():
    """Verify GET /api/health returns 200 and model status."""
    res = client.get("/api/health")
    assert res.status_code == 200
    data = res.json()
    assert data["status"] == "healthy"
    assert data["model_available"] is True


def test_pywavelets_dependency_is_available():
    import pywt

    assert pywt.Wavelet("db4").name == "db4"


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


def test_job_manager_recovers_completed_job_from_disk(tmp_path):
    job_dir = tmp_path / "jobs" / "job_20261220_recovered"
    evaluation_dir = job_dir / "evaluation"
    evaluation_dir.mkdir(parents=True)
    (evaluation_dir / "prediction_results.csv").write_text(
        "Window,Prediction\n1,72.4825\n2,72.4811\n",
        encoding="utf-8",
    )

    recovered_manager = JobManager(tmp_path)
    job = recovered_manager.get_job("job_20261220_recovered")

    assert job is not None
    assert job.status == JobStatus.COMPLETED
    assert job.result["estimated_bpm"] == 72.48
    assert job.result["num_windows"] == 2
