# Nearest-symptom image search

Finds the training images that look most like a leaf photo, using DINOv2 embeddings and FAISS.

- **Install** (Python 3.10, the backend's environment; CPU build of torch):
  `pip install -c retrieval/constraints.txt torch torchvision timm faiss-cpu --extra-index-url https://download.pytorch.org/whl/cpu`
- **Build the index:** `python retrieval/build_index.py data/processed/train --out retrieval/index`
  Uses a GPU if there is one (try `--batch-size 128 --workers 4`). Writes `cropai.index` and `cropai_meta.json`; keep them together.
- **Search:** load once with `searcher = NearestSymptomSearch("retrieval/index", image_root="data/processed/train")`
  (from `retrieval.search`), then call `searcher.search(pil_image, k=10)`. It returns `top3`, `examples` and `best_similarity`.
- **FastAPI:** call `search()` from a plain `def` endpoint or with `run_in_threadpool`. Thread-safety notes are at the top of `search.py`.
- **Test:** `python retrieval/test_smoke.py` (CPU only). The first run downloads about 350 MB of model weights.
