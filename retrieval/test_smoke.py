"""CPU smoke test: index 150 training images (3 classes), query 5 validation images.

    python retrieval/test_smoke.py        (or: pytest retrieval/test_smoke.py -s)

The first run downloads the DINOv2 weights (about 350 MB).
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # CPU only; must be set before torch is imported

import random
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from search import NearestSymptomSearch

DATA = HERE.parent / "data" / "processed"
CLASSES = ["Apple___Apple_scab", "Corn_(maize)___Common_rust_", "Tomato___Late_blight"]
PER_CLASS = 50
QUERIES_PER_CLASS = [2, 2, 1]


def sample(split, label, count, rng):
    return rng.sample(sorted((DATA / split / label).iterdir()), count)


def test_smoke():
    rng = random.Random(0)
    with tempfile.TemporaryDirectory() as tmp:
        images, out = Path(tmp) / "images", Path(tmp) / "index"
        for label in CLASSES:
            (images / label).mkdir(parents=True)
            for path in sample("train", label, PER_CLASS, rng):
                shutil.copy(path, images / label)
        (images / CLASSES[0] / "broken.jpg").write_bytes(b"not an image")  # must be skipped

        subprocess.run([sys.executable, str(HERE / "build_index.py"), str(images), "--out", str(out)],
                       check=True)
        searcher = NearestSymptomSearch(out, image_root=images)
        assert searcher.index.ntotal == PER_CLASS * len(CLASSES)

        queries = [(label, path) for label, count in zip(CLASSES, QUERIES_PER_CLASS)
                   for path in sample("val", label, count, rng)]
        results = []
        for label, path in queries:
            with Image.open(path) as image:
                result = searcher.search(image, k=10)
            results.append(result)
            top = result["top3"][0]
            print(f"{'ok  ' if top['label'] == label else 'FAIL'} true={label}  top1={top['label']} "
                  f"score={top['score']:.2f}  best_similarity={result['best_similarity']:.3f}")

        for (label, _), result in zip(queries, results):
            assert result["top3"][0]["label"] == label
            assert abs(sum(item["score"] for item in result["top3"]) - 1) < 1e-6  # only 3 classes exist
            assert len(result["examples"]) == 6
            assert all(Path(example["path"]).is_file() for example in result["examples"])
            assert result["best_similarity"] == result["examples"][0]["similarity"]

        # An indexed image must find itself; other image modes must work.
        indexed = images / searcher.paths[0]
        with Image.open(indexed) as image:
            assert searcher.search(image)["best_similarity"] > 0.999
            for mode in ("L", "LA", "RGBA", "P"):
                assert searcher.search(image.convert(mode))["examples"], mode
        print("ok   grayscale, RGBA and palette images")

        # Concurrent calls must give the same answers as sequential ones.
        def query(path):
            with Image.open(path) as image:
                return searcher.search(image, k=10)

        with ThreadPoolExecutor(4) as pool:
            for expected, got in zip(results, pool.map(query, [path for _, path in queries])):
                assert got["top3"][0]["label"] == expected["top3"][0]["label"]
                assert abs(got["best_similarity"] - expected["best_similarity"]) < 1e-4
        print("ok   4 concurrent threads")


if __name__ == "__main__":
    test_smoke()
    print("SMOKE TEST PASSED")
