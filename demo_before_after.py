"""Compare v0 and v1 through the real /predict endpoint on every photo in field_test.

Usage:
    py -3.10 demo_before_after.py

Runs the API in-process with FastAPI's TestClient, like tests/test_v1_parity.py, with MongoDB
replaced by an in-memory mongomock client, so the real database is never touched. Writes
before_after_all.csv and before_after_candidates.csv.
"""

import contextlib
import csv
import io
import logging
import os
import sys
from pathlib import Path

import mongomock
import pymongo

sys.dont_write_bytecode = True
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ["MODEL_VERSION"] = "v1"  # v0 is then loaded by its first ?model=v0 request

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
FIELD_DIR = ROOT / "field_test"
ALL_CSV = ROOT / "before_after_all.csv"
CANDIDATES_CSV = ROOT / "before_after_candidates.csv"
V0_MIN_WRONG_CONF = 60.0
V1_MIN_RIGHT_CONF = 70.0
PER_CLASS = 2
LIMIT = 15
COLUMNS = ["file", "true_class", "v0_class", "v0_confidence_percent", "v0_correct",
           "v0_knows_true_class", "v1_class", "v1_status", "v1_confidence_percent", "v1_correct"]


def predict(client, path, version):
    """Return (class, status, confidence in percent). A not_a_leaf reply has no class."""
    with open(path, "rb") as f:
        response = client.post(f"/predict?model={version}",
                               files={"file": (path.name, f, "image/jpeg")})
    body = response.json()
    if response.status_code != 200 or body.get("status") != "success":
        raise RuntimeError(f"{version} failed on {path.name}: {body.get('message')}")
    confidence = body.get("confidence")
    return (body.get("raw_class", ""), body.get("diagnosis_status", ""),
            float(confidence.rstrip("%")) if confidence else None)


def run():
    """Predict every image with both models and return one row per image."""
    # Replace the real MongoDB client BEFORE api.main (and api/database.py) is imported.
    mock = mongomock.MongoClient()
    pymongo.MongoClient = lambda *a, **k: mock
    from fastapi.testclient import TestClient
    from api.main import app

    files = sorted(p for p in FIELD_DIR.rglob("*") if p.is_file())
    rows = []
    with TestClient(app) as client:
        v0_classes = set(client.get("/classes?model=v0").json()["classes"])
        for path in files:
            true = path.parent.name
            v0_class, _, v0_conf = predict(client, path, "v0")
            v1_class, v1_status, v1_conf = predict(client, path, "v1")
            rows.append({
                "file": str(path.relative_to(ROOT)), "true_class": true,
                "v0_class": v0_class, "v0_confidence_percent": v0_conf,
                "v0_correct": v0_class == true, "v0_knows_true_class": true in v0_classes,
                "v1_class": v1_class, "v1_status": v1_status,
                "v1_confidence_percent": v1_conf, "v1_correct": v1_class == true,
            })
    return rows


def pick(rows):
    """Candidates with variety: every class gets its best photo before any gets a second."""
    good = [r for r in rows
            if not r["v0_correct"] and r["v0_confidence_percent"] >= V0_MIN_WRONG_CONF
            and r["v1_correct"] and r["v1_status"] == "ok"
            and r["v1_confidence_percent"] >= V1_MIN_RIGHT_CONF]
    good.sort(key=lambda r: (-(r["v0_confidence_percent"] + r["v1_confidence_percent"]), r["file"]))
    taken, ranked = {}, []
    for row in good:
        rank = taken.get(row["true_class"], 0)
        if rank < PER_CLASS:
            taken[row["true_class"]] = rank + 1
            ranked.append((rank, row))
    ranked.sort(key=lambda pair: pair[0])  # stable: keeps the confidence order within a rank
    return [row for _, row in ranked[:LIMIT]]


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def main():
    sys.stdout.reconfigure(errors="replace")
    # The API prints its own progress; only the summary below belongs on screen.
    logging.disable(logging.CRITICAL)
    log = io.StringIO()
    try:
        with contextlib.redirect_stdout(log):
            rows = run()
    except Exception:
        sys.stderr.write(log.getvalue()[-3000:])
        raise

    candidates = pick(rows)
    write(ALL_CSV, rows)
    write(CANDIDATES_CSV, candidates)

    print(f"Images: {len(rows)}")
    print(f"v0 right: {sum(r['v0_correct'] for r in rows)}")
    print(f"v1 right: {sum(r['v1_correct'] for r in rows)}")
    print(f"v0 wrong, v1 right: {sum(r['v1_correct'] and not r['v0_correct'] for r in rows)}")
    print(f"v0 right, v1 wrong: {sum(r['v0_correct'] and not r['v1_correct'] for r in rows)}")
    print(f"\nCandidates ({len(candidates)}):")
    for r in candidates:
        print(f"  {r['file']}\n    true: {r['true_class']}\n"
              f"    v0:   {r['v0_class']} ({r['v0_confidence_percent']:.2f}%)\n"
              f"    v1:   {r['v1_class']} ({r['v1_confidence_percent']:.2f}%)")


if __name__ == "__main__":
    main()
