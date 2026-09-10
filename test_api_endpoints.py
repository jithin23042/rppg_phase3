"""
test_api_endpoints.py
---------------------
Tests FastAPI endpoints: health, upload, analyze, status, result, outputs, download.
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.resolve()
sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from web.backend.app import app

client = TestClient(app)

print("=" * 60)
print("TESTING FASTAPI ENDPOINTS")
print("=" * 60)

# 1. Health check
res = client.get("/api/health")
print(f"GET /api/health -> status {res.status_code}")
print(f"Response: {res.json()}")
assert res.status_code == 200
assert res.json()["model_available"] is True

# 2. Upload video
video_path = PROJECT_ROOT / "data" / "raw" / "subject1" / "vid.avi"
with open(video_path, "rb") as f:
    res = client.post(
        "/api/upload",
        files={"file": ("vid.avi", f, "video/x-msvideo")},
    )
print(f"\nPOST /api/upload -> status {res.status_code}")
print(f"Response: {res.json()}")
assert res.status_code == 200
job_id = res.json()["job_id"]
print(f"Uploaded successfully, job_id: {job_id}")

# 3. Start analysis
res = client.post(f"/api/analyze/{job_id}")
print(f"\nPOST /api/analyze/{job_id} -> status {res.status_code}")
print(f"Response: {res.json()}")
assert res.status_code == 200

# 4. Monitor until completed
print(f"\nMonitoring job {job_id} ...")
max_wait = 180
start = time.time()
completed = False

while time.time() - start < max_wait:
    res = client.get(f"/api/result/{job_id}")
    if res.status_code == 200:
        data = res.json()
        if data.get("status") == "completed":
            print(f"Job completed in {time.time() - start:.1f}s!")
            completed = True
            break
    elif res.status_code == 500:
        print(f"Job failed: {res.json()}")
        break
    time.sleep(3)

assert completed, "Job did not complete within timeout"

# 5. Verify result payload
res = client.get(f"/api/result/{job_id}")
print(f"\nGET /api/result/{job_id} -> status {res.status_code}")
data = res.json()
assert res.status_code == 200
assert data["status"] == "completed"
result = data["result"]
print(f"Estimated BPM: {result['estimated_bpm']}")
print(f"Windows: {result['num_windows']}")
print(f"Predictions per window: {result['predictions_per_window']}")
if result.get("metrics"):
    print(f"MAE: {result['metrics']['mae']} BPM")
    print(f"RMSE: {result['metrics']['rmse']} BPM")
    print(f"Pearson: {result['metrics']['pearson']}")

# 6. List outputs
res = client.get(f"/api/outputs/{job_id}")
print(f"\nGET /api/outputs/{job_id} -> {len(res.json()['files'])} files generated")
assert res.status_code == 200
assert len(res.json()["files"]) > 0

# 7. Test download
res = client.get(f"/api/download/{job_id}")
print(f"\nGET /api/download/{job_id} -> status {res.status_code}")
assert res.status_code == 200
assert len(res.content) > 1000
print(f"ZIP archive size: {len(res.content):,} bytes")

print("\n" + "=" * 60)
print("ALL FASTAPI ENDPOINTS PASSED SUCCESSFULLY!")
print("=" * 60)
