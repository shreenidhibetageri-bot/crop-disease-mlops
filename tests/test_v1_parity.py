"""v1 through the real API must agree with eval_v1.py (variant B).

    py -3.10 -m pytest tests/test_v1_parity.py -s

MongoDB is replaced with an in-memory mongomock client; the real database is never touched.
Needs v1/ and field_test/, which are not in git.
"""

import os
import random
import sys
from pathlib import Path

import mongomock
import pymongo
import pytest
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.environ["MODEL_VERSION"] = "v1"  # so that startup does not load TensorFlow

IMAGES = 30
V0_KEYS = {"status", "plant", "disease", "health_status", "confidence", "raw_class", "response_time"}
V1_KEYS = {"model_version", "diagnosis_status", "top3", "similar_cases"}


@pytest.fixture(scope="module")
def client():
    # Replace the real MongoDB client BEFORE api.main (and api/database.py) is imported.
    pymongo.MongoClient = lambda *a, **k: mongomock.MongoClient()
    from fastapi.testclient import TestClient
    from api.main import app
    with TestClient(app) as c:
        yield c


def post(client, path, query="?model=v1"):
    with open(path, "rb") as f:
        response = client.post(f"/predict{query}", files={"file": (path.name, f, "image/jpeg")})
    assert response.status_code == 200
    return response.json()


def test_v1_is_loaded_at_startup(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}
    assert "tensorflow" not in sys.modules


def test_stats_and_classes_per_version(client):
    stats = client.get("/stats").json()  # MODEL_VERSION=v1 is the default here
    assert stats["model_version"] == "v1" and stats["total_classes"] == 71
    assert stats["accuracy"] == "78.0%" and "97.76" not in str(stats)
    found = {k: (v["images"], v["top1"], v["top3"]) for k, v in stats["evaluations"].items()}
    assert found["lab_val"][1] == "99.1%"
    assert found["field_test"] == (3258, "78.0%", "92.8%")
    assert found["plantdoc"] == (236, "60.6%", "93.2%")

    assert client.get("/stats?model=v0").json() == {
        "total_classes": 38, "accuracy": "97.76%", "model": "EfficientNetB0", "response_time": "0.098s"}
    assert client.get("/classes").json()["total"] == 71
    v0 = client.get("/classes?model=v0").json()
    assert v0["total"] == 38 and None not in v0["classes"]


def test_v1_matches_eval_v1(client):
    import eval_v1
    import v1_model  # the module object api/main.py uses

    names = v1_model.class_names()
    files = sorted(p for p in (ROOT / "field_test").rglob("*") if p.is_file())
    files = random.Random(0).sample(files, IMAGES)
    transform = eval_v1.VARIANTS["B"][1]
    expected, skipped = eval_v1.predict_files(
        eval_v1.load_model(len(names)), transform, [(p, None) for p in files])
    assert skipped == 0 and len(expected) == IMAGES

    mismatches, rejected, statuses = [], 0, set()
    for path, _, probs in expected:
        want, want_conf = names[int(probs.argmax())], float(probs.max())
        body = post(client, path)
        assert V0_KEYS | V1_KEYS <= body.keys(), body
        if body["diagnosis_status"] == "not_a_leaf":
            # The API gives no diagnosis here, so compare the classifier behind it instead.
            rejected += 1
            with Image.open(path) as image:
                got, got_conf = v1_model.classify(image)[0]
        else:
            got, got_conf = body["raw_class"], float(body["confidence"].rstrip("%")) / 100
            assert body["top3"][0]["class"] == got
            assert body["diagnosis_status"] == ("ok" if got_conf >= 0.5 else "uncertain")
            # Treatment only for a confident diagnosis of a diseased leaf
            treated = body["diagnosis_status"] == "ok" and body["health_status"] == "Diseased"
            assert ("recommendation" in body) == treated
            if treated:
                assert "agricultural officer" in body["recommendation"]["note"]
            if body["diagnosis_status"] == "uncertain":
                assert "uncertain" in body["message"] and body["top3"] and body["similar_cases"]
            statuses.add(body["diagnosis_status"])
        if got != want or abs(got_conf - want_conf) > 1e-3:
            mismatches.append(f"{path.name}: API {got} {got_conf:.4f}, eval_v1 {want} {want_conf:.4f}")

    print(f"\nparity: {IMAGES - len(mismatches)}/{IMAGES} match, {rejected} rejected as not_a_leaf")
    assert not mismatches, "\n".join(mismatches)
    assert statuses == {"ok", "uncertain"}  # the sample covers both


def test_similar_cases_and_thumbnails(client):
    body = post(client, next((ROOT / "v1/index/thumbs/Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot").iterdir()))
    cases = body["similar_cases"]
    assert len(cases) == 3
    assert cases == sorted(cases, key=lambda case: -case["similarity"])
    for case in cases:
        response = client.get(case["thumbnail_url"])
        assert response.status_code == 200 and response.headers["content-type"] == "image/jpeg"


def test_not_a_leaf_gives_no_diagnosis(client):
    body = post(client, sorted((ROOT / "field_test_nonleaf").iterdir())[0])
    assert body["diagnosis_status"] == "not_a_leaf"
    assert body["raw_class"] is None and body["top3"] == [] and "recommendation" not in body
    assert body["status"] == "error" and body["message"]  # the frontend shows the message


def test_no_invented_doses(client):
    import v1_model
    from src.dosage import DISEASE_DOSAGE
    for name in v1_model.class_names():
        advice = v1_model.recommendation(name)
        if name in DISEASE_DOSAGE:
            assert advice == {**DISEASE_DOSAGE[name], "note": v1_model.VERIFY_NOTE}
        else:
            assert advice["dosage"] is None and advice["medicine"] is None
            assert advice["message"] == v1_model.NO_DOSAGE_MESSAGE


def test_model_switch(client):
    path = sorted((ROOT / "sample" / "Tomato___Late_blight").iterdir())[0]
    assert post(client, path, "")["model_version"] == "v1"  # MODEL_VERSION is the default
    assert "tensorflow" not in sys.modules, "v1 must not load TensorFlow"
    v0 = post(client, path, "?model=v0")
    assert v0["raw_class"] == "Tomato___Late_blight" and "model_version" not in v0
    assert "tensorflow" in sys.modules
    with open(path, "rb") as f:
        assert client.post("/predict?model=v9", files={"file": f}).status_code == 422
