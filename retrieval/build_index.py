"""Embed a folder of labelled images and save a FAISS index for search.py.

    python retrieval/build_index.py <image_root> --out retrieval/index

<image_root> has one sub-folder per class (for example Tomato___Late_blight).
"""

import argparse
import json
import sys
from pathlib import Path

import faiss
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from search import IMAGE_SIZE, INDEX_FILE, META_FILE, MODEL_NAME, embed, load_encoder, to_rgb

EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}


class ImageFiles(Dataset):
    """Yields (position, tensor), or (position, None) if the image cannot be read."""

    def __init__(self, files, transform):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        try:
            with Image.open(self.files[i]) as image:
                return i, self.transform(to_rgb(image))
        except Exception as exc:
            tqdm.write(f"WARNING: skipping unreadable image {self.files[i]}: {exc}")
            return i, None


def collate(samples):
    samples = [(i, tensor) for i, tensor in samples if tensor is not None]
    if not samples:
        return [], None
    positions, tensors = zip(*samples)
    return list(positions), torch.stack(tensors)


def main():
    parser = argparse.ArgumentParser(description="Build the nearest-symptom image index.")
    parser.add_argument("image_root", type=Path)
    parser.add_argument("--out", type=Path, default=Path("retrieval/index"))
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0,
                        help="image-loading processes; 2-4 helps on a GPU")
    args = parser.parse_args()
    if not args.image_root.is_dir():
        parser.error(f"not a folder: {args.image_root}")

    files = [
        path
        for folder in sorted(args.image_root.iterdir()) if folder.is_dir()
        for path in sorted(folder.iterdir()) if path.suffix.lower() in EXTENSIONS
    ]
    if not files:
        parser.error(f"no images in the sub-folders of {args.image_root}")

    model, transform, device = load_encoder()
    print(f"Embedding {len(files)} images with {MODEL_NAME} on {device}")
    loader = DataLoader(ImageFiles(files, transform), batch_size=args.batch_size,
                        num_workers=args.workers, collate_fn=collate)

    index = faiss.IndexFlatIP(model.num_features)
    kept = []
    with tqdm(total=len(files), unit="img") as progress:
        for positions, batch in loader:
            if positions:
                index.add(embed(model, batch, device))
                kept.extend(files[i] for i in positions)
            progress.update(min(args.batch_size, len(files) - progress.n))
    if not kept:
        sys.exit("No readable images, nothing saved.")

    args.out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(args.out / INDEX_FILE))
    meta = {
        "model": MODEL_NAME,
        "image_size": IMAGE_SIZE,
        "paths": [path.relative_to(args.image_root).as_posix() for path in kept],
        "labels": [path.parent.name for path in kept],
    }
    (args.out / META_FILE).write_text(json.dumps(meta), encoding="utf-8")
    print(f"Saved {index.ntotal} vectors from {len(set(meta['labels']))} classes to {args.out} "
          f"({len(files) - len(kept)} unreadable skipped)")


if __name__ == "__main__":
    main()
