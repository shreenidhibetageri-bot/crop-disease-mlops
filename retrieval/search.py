"""Nearest-symptom image search: find the training images most similar to a photo.

    from retrieval.search import NearestSymptomSearch
    searcher = NearestSymptomSearch("retrieval/index")   # once, at startup
    result = searcher.search(pil_image, k=10)

Thread-safety: after __init__ the model, transform and index are only read, so one
instance can serve concurrent search() calls without a lock. Two rules for callers:
  * Give each call its own PIL image. PIL loads pixels lazily, so one Image object
    must not be used by several threads at once.
  * search() blocks while it computes. In FastAPI, call it from a plain "def" endpoint
    or through run_in_threadpool, never directly inside "async def".
Each server process loads its own copy of the model and index.
"""

import json
from collections import defaultdict
from pathlib import Path

import faiss
import timm
import torch
from PIL import Image, ImageOps
from timm.data import create_transform, resolve_model_data_config

MODEL_NAME = "vit_base_patch14_dinov2.lvd142m"
IMAGE_SIZE = 224
INDEX_FILE = "cropai.index"
META_FILE = "cropai_meta.json"
MAX_EXAMPLES = 6


def load_encoder(model_name=MODEL_NAME, image_size=IMAGE_SIZE):
    """Return (model, transform, device). build_index.py uses this too, so indexed
    images and query images always get the same preprocessing."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = timm.create_model(model_name, pretrained=True, num_classes=0, img_size=image_size)
    model.eval().to(device)
    config = resolve_model_data_config(model)
    config["input_size"] = (3, image_size, image_size)  # the default for this model is 518
    return model, create_transform(**config, is_training=False), device


def to_rgb(image):
    """Convert any PIL image to RGB: apply EXIF rotation, put transparency on white."""
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        white = Image.new("RGBA", image.size, (255, 255, 255, 255))
        image = Image.alpha_composite(white, image)
    return image.convert("RGB")


@torch.inference_mode()
def embed(model, batch, device):
    """Embed a batch of transformed images as L2-normalised float32 vectors."""
    features = model(batch.to(device))
    return torch.nn.functional.normalize(features, dim=1).cpu().numpy().astype("float32")


class NearestSymptomSearch:
    def __init__(self, index_dir, image_root=None):
        """index_dir: folder written by build_index.py.
        image_root: if given, example paths are returned joined to it; otherwise they
        are relative to the image_root the index was built from."""
        index_dir = Path(index_dir)
        meta = json.loads((index_dir / META_FILE).read_text(encoding="utf-8"))
        self.paths = meta["paths"]
        self.labels = meta["labels"]
        self.image_root = Path(image_root) if image_root is not None else None

        self.index = faiss.read_index(str(index_dir / INDEX_FILE))
        if not self.index.ntotal == len(self.paths) == len(self.labels):
            raise ValueError(f"{INDEX_FILE} and {META_FILE} in {index_dir} do not match; rebuild the index")

        self.model, self.transform, self.device = load_encoder(meta["model"], meta["image_size"])

    def search(self, pil_image, k=10):
        """Return the labels and images most similar to pil_image.

        top3: up to 3 of {label, score}. Each of the k neighbours votes for its label
            with its similarity; scores are shares of all k votes, so they add up to 1
            over every label found, and to less than 1 here if more than 3 were found.
        examples: up to 6 nearest images as {label, path, similarity}, best first.
        best_similarity: cosine similarity of the nearest image (1.0 = identical).
        """
        if k < 1:
            raise ValueError("k must be at least 1")
        batch = self.transform(to_rgb(pil_image)).unsqueeze(0)
        vector = embed(self.model, batch, self.device)
        similarities, ids = self.index.search(vector, min(k, self.index.ntotal))
        hits = [(int(i), float(s)) for i, s in zip(ids[0], similarities[0])]

        votes = defaultdict(float)
        for i, similarity in hits:
            votes[self.labels[i]] += max(similarity, 1e-6)  # cosine can be negative
        total = sum(votes.values())
        ranked = sorted(votes.items(), key=lambda item: item[1], reverse=True)

        return {
            "top3": [{"label": label, "score": vote / total} for label, vote in ranked[:3]],
            "examples": [
                {"label": self.labels[i], "path": self._path(i), "similarity": similarity}
                for i, similarity in hits[:MAX_EXAMPLES]
            ],
            "best_similarity": hits[0][1],
        }

    def _path(self, i):
        return self.paths[i] if self.image_root is None else str(self.image_root / self.paths[i])
