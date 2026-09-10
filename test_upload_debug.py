import io
from fastapi.testclient import TestClient
from web.backend.app import app

client = TestClient(app)
dummy_bytes = b"RIFF....AVI "
res = client.post("/api/upload", files={"file": ("vid.avi", dummy_bytes, "video/x-msvideo")})
print("Status:", res.status_code)
print("Response:", res.json())
