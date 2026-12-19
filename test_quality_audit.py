"""
Quality audit tests for the CropAI project (Activity 2).

Run from the project root:   pytest -v --tb=short
The database layer is replaced with an in-memory mongomock client so that the
live MongoDB Atlas database is never touched.
"""
import io
import json
import os
import sys
import time

import mongomock
import pymongo
import pytest
from PIL import Image

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
RESULTS = []


def record(tid, aspect, scenario, expected, actual, ok):
    RESULTS.append(dict(id=tid, aspect=aspect, scenario=scenario,
                        expected=expected, actual=str(actual), status="PASS" if ok else "FAIL"))


@pytest.fixture(scope="session", autouse=True)
def dump_results():
    yield
    with open(os.path.join(ROOT, "results.json"), "w") as f:
        json.dump(RESULTS, f, indent=2)


@pytest.fixture(scope="session")
def client():
    # Replace the real MongoDB client BEFORE api.main (and api/database.py) is imported.
    pymongo.MongoClient = lambda *a, **k: mongomock.MongoClient()
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:          # context manager runs the startup event (loads the model)
        yield c


def png_bytes(mode="RGB", size=(256, 256), color=(30, 120, 30)):
    buf = io.BytesIO()
    Image.new(mode, size, color).save(buf, format="PNG")
    return buf.getvalue()


# ---------------------------------------------------------------- TC-01
def test_tc01_health_and_model_loaded(client):
    r = client.get("/health")
    body = r.json()
    ok = r.status_code == 200 and body == {"status": "ok", "model_loaded": True}
    record("TC-01", "Functionality", "GET /health after startup",
           "HTTP 200 and model_loaded = true", f"HTTP {r.status_code} {body}", ok)
    assert ok


# ---------------------------------------------------------------- TC-02
def test_tc02_classes_endpoint(client):
    r = client.get("/classes")
    body = r.json()
    names = body["classes"]
    ok = (r.status_code == 200 and body["total"] == 38 and None not in names
          and "Tomato___Late_blight" in names)
    record("TC-02", "Functionality", "GET /classes returns all disease classes",
           "HTTP 200, 38 class names, no empty entries",
           f"HTTP {r.status_code}, total={body['total']}", ok)
    assert ok


# ---------------------------------------------------------------- TC-03
def test_tc03_prediction_accuracy_on_sample(client):
    sample = os.path.join(ROOT, "sample")
    names = client.get("/classes").json()["classes"]
    total = correct = 0
    wrong = []
    times = []
    for cls in sorted(os.listdir(sample)):
        if cls not in names:           # stray folder handled in TC-08
            continue
        for fn in sorted(os.listdir(os.path.join(sample, cls))):
            with open(os.path.join(sample, cls, fn), "rb") as fh:
                t = time.time()
                r = client.post("/predict", files={"file": (fn, fh, "image/jpeg")})
                times.append(time.time() - t)
            body = r.json()
            total += 1
            if body.get("raw_class") == cls:
                correct += 1
            else:
                wrong.append((cls, body.get("raw_class"), body.get("confidence")))
    acc = correct / total * 100
    avg = sum(times) / len(times)
    ok = acc >= 90.0
    record("TC-03", "Functionality", f"Predict {total} held-out test images (5 per class)",
           "Accuracy of at least 90% (project reports 97.76%)",
           f"{correct}/{total} correct = {acc:.1f}%; mean API latency {avg*1000:.0f} ms; "
           f"mistakes: {wrong}", ok)
    assert ok


# ---------------------------------------------------------------- TC-04
def test_tc04_invalid_upload_rejected(client):
    r = client.post("/predict", files={"file": ("notes.txt", b"this is not an image", "text/plain")})
    ok = 400 <= r.status_code < 500
    record("TC-04", "Reliability", "Upload a text file to /predict",
           "HTTP 4xx (400/415/422) with an error message",
           f"HTTP {r.status_code} {r.json()}", ok)
    assert ok


# ---------------------------------------------------------------- TC-05
@pytest.mark.parametrize("label,mode,size,color", [
    ("grayscale 256x256", "L", (256, 256), 120),
    ("RGBA PNG 256x256", "RGBA", (256, 256), (30, 120, 30, 200)),
    ("tiny 1x1 image", "RGB", (1, 1), (0, 128, 0)),
    ("large 4000x3000 image", "RGB", (4000, 3000), (30, 120, 30)),
])
def test_tc05_unusual_images(client, label, mode, size, color):
    r = client.post("/predict", files={"file": ("x.png", png_bytes(mode, size, color), "image/png")})
    body = r.json()
    ok = r.status_code == 200 and body.get("status") == "success"
    record("TC-05", "Compatibility", f"Predict with unusual input: {label}",
           "Prediction succeeds (status = success)", f"HTTP {r.status_code} {body.get('status')} "
           f"{body.get('message', '')}", ok)
    assert ok


# ---------------------------------------------------------------- TC-06
def test_tc06_user_data_protection(client):
    payload = {"name": "Audit User", "email": "audit@example.com", "password": "S3cret-Pass!"}
    s = client.post("/api/users/signup", json=payload)
    g = client.get("/api/users/audit@example.com")          # no authentication supplied
    user = g.json().get("user", {}) or {}
    stored_plain = user.get("password") == payload["password"]
    exposed = "password" in user
    ok = (not exposed) and (not stored_plain)
    record("TC-06", "Security", "Sign up, then read the profile without logging in",
           "Password is hashed and never returned; profile needs authentication",
           f"signup HTTP {s.status_code}; unauthenticated GET HTTP {g.status_code}; "
           f"password field returned = {exposed}; returned value equals plain text = {stored_plain}", ok)
    assert ok


# ---------------------------------------------------------------- TC-07
def test_tc07_database_failure_status_code(client):
    import database as dbmod        # the module object api/main.py really uses
    saved_db = dbmod.db
    class Boom:
        def __getattr__(self, name):
            raise pymongo.errors.ServerSelectionTimeoutError("database unreachable")
    client.post("/api/users/signup", json={"name": "Real User", "email": "real@example.com", "password": "pw123456"})
    dbmod.db = Boom()
    try:
        r = client.post("/api/users/login", json={"email": "real@example.com", "password": "pw123456"})
        h = client.get("/api/statistics")
    finally:
        dbmod.db = saved_db
    ok = r.status_code >= 500 or h.status_code >= 500
    record("TC-07", "Reliability", "Database unavailable during login / statistics",
           "HTTP 5xx (e.g. 503) with a clear 'database unavailable' message; valid credentials must not be reported as invalid",
           f"login HTTP {r.status_code} {r.json()}; statistics HTTP {h.status_code} {h.json()}", ok)
    assert ok


# ---------------------------------------------------------------- TC-08
def test_tc08_dataset_split_consistency():
    # split_listing.json = {"train": N, "val": N, "test": N}: number of class folders per split
    listing = json.load(open(os.path.join(ROOT, "split_listing.json")))
    ok = listing["train"] == listing["val"] == listing["test"] == 38
    record("TC-08", "Reliability", "Number of class folders in train / val / test splits",
           "38 / 38 / 38", f"{listing['train']} / {listing['val']} / {listing['test']}", ok)
    assert ok


# ---------------------------------------------------------------- TC-09
def test_tc09_dependencies_declared():
    req = open(os.path.join(ROOT, "requirements.txt"), encoding="utf-8").read().lower()
    imports_pymongo = "pymongo" in open(os.path.join(ROOT, "api", "database.py"), encoding="utf-8").read()
    declared = "pymongo" in req
    ok = (not imports_pymongo) or declared
    record("TC-09", "Compatibility", "requirements.txt lists every package api/ imports (pymongo)",
           "pymongo is declared, so the Docker image can start the API",
           f"api/database.py imports pymongo = {imports_pymongo}; declared in requirements.txt = {declared}", ok)
    assert ok
