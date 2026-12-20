"""
CropAI v1: PyTorch leaf classifier (71 classes) plus the similar-matches search.

Importing this module is cheap. torch, timm and faiss are only imported, and the models only
loaded, by load(): at startup when MODEL_VERSION=v1, otherwise by the first call to predict().
"""

import json
import os
import sys
import threading
from urllib.parse import quote

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)  # for src/ and retrieval/

from src.dosage import DISEASE_DOSAGE

# ═══════════════ CONFIGURATION ═══════════════
# Status thresholds.
# Below this best cosine similarity the photo is not treated as a leaf. Measured: flowers and
# pets have a 90th percentile of 0.345, real leaves a 10th percentile of about 0.6.
MIN_LEAF_SIMILARITY = 0.50
# Below this top-1 softmax confidence the diagnosis is marked "uncertain".
MIN_CONFIDENCE = 0.50
TOP_CLASSES = 3
SIMILAR_CASES = 3

# Preprocessing. These values are variant B of eval_v1.py.
# For variant A use RESIZE_METHOD = "center_crop" and RESIZE_SIZE = 256.
RESIZE_METHOD = "direct"  # "direct": squash to a square. "center_crop": resize short side, then crop.
RESIZE_SIZE = 224
INPUT_SIZE = 224
NORMALIZE_MEAN = (0.485, 0.456, 0.406)
NORMALIZE_STD = (0.229, 0.224, 0.225)

MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
MODEL_PATH = os.path.join(ROOT_DIR, "v1", "model", "convnext_tiny_cropai.pt")
CLASSES_PATH = os.path.join(ROOT_DIR, "v1", "model", "classes.json")
RESULTS_PATH = os.path.join(ROOT_DIR, "v1", "model", "results.json")
PLANTDOC_PATH = os.path.join(ROOT_DIR, "v1", "model", "plantdoc_eval.json")
LATENCY_PATH = os.path.join(ROOT_DIR, "v1", "model", "latency.json")
INDEX_DIR = os.path.join(ROOT_DIR, "v1", "index")
THUMBS_DIR = os.path.join(INDEX_DIR, "thumbs")
THUMBS_URL = "/v1/thumbs"

NO_DOSAGE_MESSAGE = ("no verified dosage information for this class; "
                     "consult a local agricultural officer")
VERIFY_NOTE = "Verify with a local agricultural officer before applying any chemical."
NOT_A_LEAF_MESSAGE = ("This doesn't look like a crop leaf. "
                      "Try a close, well-lit photo of one leaf.")
UNCERTAIN_MESSAGE = ("The result is uncertain, so no treatment is given. Compare the candidates "
                     "and similar cases, or try a clearer photo.")

# ═══════════════ LAZY LOADING ═══════════════
_lock = threading.Lock()
_classifier = None  # (model, transform, class names)
_searcher = None


def _read_json(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def class_names():
    return _read_json(CLASSES_PATH)


def stats():
    """Measured accuracy for /stats. "accuracy" is the PlantWild field test, not the lab figure."""
    def score(entry, dataset):
        return {"dataset": dataset, "images": entry["n"],
                "top1": f"{entry['top1']:.1%}", "top3": f"{entry['top3']:.1%}"}

    results, plantdoc = _read_json(RESULTS_PATH), _read_json(PLANTDOC_PATH)
    # Measured by hand. Without the file the pages show no speed for v1.
    latency = _read_json(LATENCY_PATH) if os.path.exists(LATENCY_PATH) else None
    return {
        "model_version": "v1",
        "total_classes": len(class_names()),
        "total_crops": len({name.split("___")[0] for name in class_names()}),
        "accuracy": f"{results['field_test']['top1']:.1%}",
        "model": "ConvNeXt-Tiny",
        "response_time": f"{latency['mean_seconds']:.2f}s" if latency else None,
        "response_time_measured": f"mean of {latency['n']} {latency['measured']}" if latency else None,
        "evaluations": {
            "lab_val": score(results["lab_val"], "Lab validation photos"),
            "field_test": score(results["field_test"], "PlantWild field photos"),
            "plantdoc": {**score(plantdoc, plantdoc["dataset"]), "classes": plantdoc["classes"],
                         "v0_top1": f"{plantdoc['v0_top1']:.1%}"},
        },
    }


def is_loaded():
    return _classifier is not None and _searcher is not None


def _build_transform():
    from torchvision import transforms
    if RESIZE_METHOD == "direct":
        resize = [transforms.Resize((RESIZE_SIZE, RESIZE_SIZE))]
    elif RESIZE_METHOD == "center_crop":
        resize = [transforms.Resize(RESIZE_SIZE), transforms.CenterCrop(INPUT_SIZE)]
    else:
        raise ValueError(f"Unknown RESIZE_METHOD: {RESIZE_METHOD}")
    # ToTensor already divides by 255; do not scale again.
    return transforms.Compose(
        [*resize, transforms.ToTensor(), transforms.Normalize(NORMALIZE_MEAN, NORMALIZE_STD)])


def load():
    """Load both models once. Requests that arrive meanwhile wait for the same load."""
    global _classifier, _searcher
    with _lock:
        if _searcher is None:
            from retrieval.search import NearestSymptomSearch
            _searcher = NearestSymptomSearch(INDEX_DIR)
        if _classifier is None:
            import timm
            import torch
            names = class_names()
            net = timm.create_model(MODEL_NAME, pretrained=False, num_classes=len(names))
            net.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
            _classifier = (net.eval(), _build_transform(), names)


# ═══════════════ PREDICTION ═══════════════
def classify(image):
    """Return [(class name, softmax confidence 0-1), ...], best first."""
    load()
    import torch
    net, transform, names = _classifier
    with torch.inference_mode():
        probs = torch.softmax(net(transform(image.convert("RGB")).unsqueeze(0)), dim=1)[0]
    best = torch.topk(probs, TOP_CLASSES)
    return [(names[i], p) for p, i in zip(best.values.tolist(), best.indices.tolist())]


def recommendation(class_name):
    """The verified entry from src/dosage.py, or no dose at all. Never a default dose."""
    entry = DISEASE_DOSAGE.get(class_name)
    if entry is None:
        entry = {"medicine": None, "dosage": None, "frequency": None,
                 "precaution": NO_DOSAGE_MESSAGE, "message": NO_DOSAGE_MESSAGE}
    return {**entry, "note": VERIFY_NOTE}


def predict(image, base_url=""):
    """Diagnose a PIL image. Blocking: call it from a worker thread.

    "status" keeps its existing meaning for the frontend ("success" means there is a diagnosis to
    show, "error" means show "message"). "diagnosis_status" is ok, uncertain or not_a_leaf.
    Only an ok result for a diseased leaf carries a "recommendation".
    """
    load()
    found = _searcher.search(image, k=SIMILAR_CASES)

    if found["best_similarity"] < MIN_LEAF_SIMILARITY:
        return {
            "status": "error",
            "message": NOT_A_LEAF_MESSAGE,
            "diagnosis_status": "not_a_leaf",
            "model_version": "v1",
            "plant": None, "disease": None, "health_status": None,
            "confidence": None, "raw_class": None,
            "top3": [], "similar_cases": [],
        }

    top = classify(image)
    class_name, confidence = top[0]
    plant, _, disease = class_name.replace("___", "\n").replace("_", " ").partition("\n")
    is_healthy = "healthy" in disease.lower()

    result = {
        "status": "success",
        "diagnosis_status": "ok" if confidence >= MIN_CONFIDENCE else "uncertain",
        "model_version": "v1",
        "plant": plant,
        "disease": "Healthy" if is_healthy else disease,
        "health_status": "Healthy" if is_healthy else "Diseased",
        "confidence": f"{confidence * 100:.2f}%",
        "raw_class": class_name,
        "top3": [{"class": name, "confidence": f"{p * 100:.2f}%"} for name, p in top],
        "similar_cases": [
            {
                "label": case["label"],
                "similarity": round(case["similarity"], 4),
                "thumbnail_url": f"{base_url.rstrip('/')}{THUMBS_URL}/{quote(case['path'])}",
            }
            for case in found["examples"]
        ],
    }
    if result["diagnosis_status"] == "uncertain":
        result["message"] = UNCERTAIN_MESSAGE
    elif not is_healthy:
        result["recommendation"] = recommendation(class_name)
    return result
