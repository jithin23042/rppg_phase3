"""
test_backend_integration.py
---------------------------
Direct integration test of the real backend pipeline and FastAPI endpoints
using the actual UBFC Subject 1 video.
"""

import os
import sys
import time
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from web.backend.job_manager import JobManager, JobStatus, STAGE_NAMES
from web.backend.pipeline_runner import run_pipeline, CHECKPOINT_PATH
from fastapi.testclient import TestClient
from web.backend.app import app

def run_backend_pipeline_test():
    print("=" * 60)
    print("1. DIRECT BACKEND PIPELINE TEST")
    print("=" * 60)
    
    video_path = PROJECT_ROOT / "data" / "raw" / "subject1" / "vid.avi"
    assert video_path.exists(), f"Video missing: {video_path}"
    
    runtime_dir = PROJECT_ROOT / "runtime"
    manager = JobManager(runtime_dir)
    
    start_t = time.time()
    job_id = manager.create_job("vid.avi", str(video_path))
    print(f"Created job: {job_id}")
    
    # Run pipeline directly
    run_pipeline(job_id, manager)
    elapsed = time.time() - start_t
    
    job = manager.get_job(job_id)
    assert job is not None, "Job state missing"
    
    print("\n========== BACKEND PIPELINE TEST ==========")
    print(f"Video: {video_path.name}")
    print(f"Frames: {job.total_frames}")
    print(f"Stages completed: {job.stage_number}/{job.total_stages} ({job.stage})")
    if job.result:
        print(f"Prediction: {job.result['estimated_bpm']:.2f} BPM")
        print(f"Per-window: {job.result['predictions_per_window']}")
        if job.result.get('metrics'):
            print(f"MAE: {job.result['metrics']['mae']:.4f} BPM")
            print(f"RMSE: {job.result['metrics']['rmse']:.4f} BPM")
            print(f"Pearson: {job.result['metrics']['pearson']:.4f}")
    print(f"Processing time: {elapsed:.2f}s")
    print(f"Errors: {job.error or 'None'}")
    print("============================================\n")
    
    assert job.status == JobStatus.COMPLETED, f"Job failed: {job.error}"
    assert job.result is not None, "No result produced"
    assert len(job.result["predictions_per_window"]) == 10, "Expected 10 window predictions"
    
    # Check generated files in job directory
    out_dir = Path(job.output_dir)
    print(f"Job Output Directory: {out_dir}")
    gen_files = list(out_dir.rglob("*"))
    files_only = [f for f in gen_files if f.is_file()]
    print(f"Total files generated in job directory: {len(files_only)}")
    for sub in ["sample_frames", "face_detection", "face_landmarks", "face_alignment", 
                "roi_visualization", "stmaps", "stmap_visualizations", "signals", 
                "wavelet_signals", "cnn_features", "bilstm_features", "attention_features", "evaluation"]:
        sub_files = list((out_dir / sub).glob("*"))
        print(f"  - {sub}: {len(sub_files)} files")
    
    return job_id, job.result

def run_api_tests():
    print("\n" + "=" * 60)
    print("2. FASTAPI ENDPOINT TESTS")
    print("=" * 60)
    
    client = TestClient(app)
    
    # 1. Health check
    res = client.get("/api/health")
    print(f"GET /api/health -> status {res.status_code}")
    print(f"Response: {res.json()}")
    assert res.status_code == 200
    assert res.json()["model_available"] is True
    
    # 2. Upload video
    video_path = PROJECT_ROOT / "data" / "raw" / "subject1" / "vid.avi"
    with open(video_path, "rb") as f:
        file_content = f.read()
    res = client.post(
        "/api/upload",
        files={"file": ("vid.avi", file_content, "video/x-msvideo")},
    )
    print(f"\nPOST /api/upload -> status {res.status_code}")
    print(f"Response: {res.json()}")
    assert res.status_code == 200
    job_id = res.json()["job_id"]
    
    # 3. Start analysis
    res = client.post(f"/api/analyze/{job_id}")
    print(f"\nPOST /api/analyze/{job_id} -> status {res.status_code}")
    print(f"Response: {res.json()}")
    assert res.status_code == 200
    
    # 4. Poll status until completion
    print("\nPolling GET /api/status/{job_id} ...")
    max_wait = 180
    start = time.time()
    while time.time() - start < max_wait:
        res = client.get(f"/api/result/{job_id}")
        if res.status_code == 200 and res.json().get("status") == "completed":
            print("Job completed!")
            break
        elif res.status_code == 500:
            print(f"Job failed: {res.json()}")
            break
        time.sleep(2)
    
    # 5. Get result
    res = client.get(f"/api/result/{job_id}")
    print(f"\nGET /api/result/{job_id} -> status {res.status_code}")
    data = res.json()
    assert res.status_code == 200
    assert data["status"] == "completed"
    print(f"Estimated BPM: {data['result']['estimated_bpm']}")
    print(f"Predictions: {data['result']['predictions_per_window']}")
    print(f"Elapsed: {data['elapsed_seconds']}s")
    
    # 6. List outputs
    res = client.get(f"/api/outputs/{job_id}")
    print(f"\nGET /api/outputs/{job_id} -> {len(res.json()['files'])} files listed")
    assert res.status_code == 200
    assert len(res.json()["files"]) > 0

    # 7. Test download zip
    res = client.get(f"/api/download/{job_id}")
    print(f"GET /api/download/{job_id} -> status {res.status_code}, content-type: {res.headers.get('content-type')}")
    assert res.status_code == 200
    assert "zip" in res.headers.get("content-type", "")

    print("\nALL API TESTS PASSED SUCCESSFULLY!")

if __name__ == "__main__":
    run_backend_pipeline_test()
    run_api_tests()
