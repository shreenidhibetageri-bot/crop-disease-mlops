"""Evaluate the v1 crop disease model (PyTorch ConvNeXt-Tiny, 71 classes) on field photos.

Usage:
    py -3.10 eval_v1.py <leaf_folder> [<second_folder>]

Mirrors eval_field.py (the v0 version), so the two outputs can be compared line by line.
<leaf_folder> holds one sub-folder per class, named exactly like a class in
v1/model/classes.json. <second_folder> is a flat folder of non-leaf photos or of
unsupported diseases. The exact eval transform used in training is not known, so every
number is reported for two preprocessing variants, A and B. Wrong predictions of both are
saved to field_eval_wrong_v1.csv in the current directory.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
MODEL_NAME = "convnext_tiny.fb_in22k_ft_in1k"
MODEL_PATH = ROOT / "v1" / "model" / "convnext_tiny_cropai.pt"
CLASS_NAMES_PATH = ROOT / "v1" / "model" / "classes.json"
INDEX_DIR = ROOT / "v1" / "index"
WRONG_CSV = Path("field_eval_wrong_v1.csv")
BATCH_SIZE = 16

# Resize uses torchvision's default interpolation (bilinear, antialiased).
TO_INPUT = [transforms.ToTensor(), transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))]
VARIANTS = {
    "A": ("Resize 256, CenterCrop 224",
          transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224), *TO_INPUT])),
    "B": ("Resize 224x224",
          transforms.Compose([transforms.Resize((224, 224)), *TO_INPUT])),
}


def load_model(num_classes):
    """The .pt file is a plain state_dict; strict loading fails if it does not fit."""
    model = timm.create_model(MODEL_NAME, pretrained=False, num_classes=num_classes)
    model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu", weights_only=True))
    return model.eval()


def read_image(path):
    """Open as RGB; this also handles grayscale, RGBA and palette images."""
    with Image.open(path) as im:
        return im.convert("RGB")


def predict_files(model, transform, items):
    """Predict (path, label) items in batches. Returns the results and the number of
    unreadable images that were skipped."""
    results, batch, kept = [], [], []
    skipped = 0

    @torch.inference_mode()
    def flush():
        if batch:
            probs = torch.softmax(model(torch.stack(batch)), dim=1).numpy()
            results.extend((path, label, p) for (path, label), p in zip(kept, probs))
            batch.clear()
            kept.clear()

    for path, label in items:
        try:
            batch.append(transform(read_image(path)))
        except Exception as exc:
            print(f"WARNING: skipping unreadable image {path}: {exc}")
            skipped += 1
            continue
        kept.append((path, label))
        if len(batch) == BATCH_SIZE:
            flush()
    flush()
    return results, skipped


def files_in(folder):
    return sorted(p for p in folder.iterdir() if p.is_file())


def print_group(name, values):
    if not values:
        print(f"  {name}: n=0")
        return
    a = np.array(values) * 100
    print(f"  {name}: n={len(a)}  min={a.min():.1f}%  median={np.median(a):.1f}%  "
          f"p90={np.percentile(a, 90):.1f}%  max={a.max():.1f}%")


def evaluate(model, transform, class_names, items, second_files, second_name):
    """Print the full report for one variant and return its wrong predictions."""
    results, skipped = predict_files(model, transform, items)
    if not results:
        sys.exit("No readable leaf images found.")

    total = len(results)
    top1 = top3 = 0
    per_class = {}  # label -> [correct, total]
    wrong = []
    correct_conf, wrong_conf = [], []

    for path, label, probs in results:
        order = np.argsort(probs)[::-1]
        pred = int(order[0])
        conf = float(probs[pred])
        stats = per_class.setdefault(label, [0, 0])
        stats[1] += 1
        top3 += label in order[:3]
        if pred == label:
            top1 += 1
            stats[0] += 1
            correct_conf.append(conf)
        else:
            wrong_conf.append(conf)
            wrong.append((class_names[label], class_names[pred], conf * 100, path.name))

    print(f"\nTotal images: {total}")
    print(f"Unreadable images skipped: {skipped}")
    print(f"Top-1 accuracy: {top1 / total * 100:.2f}% ({top1}/{total})")
    print(f"Top-3 accuracy: {top3 / total * 100:.2f}% ({top3}/{total})")

    print("\nPer class (worst first):")
    for label, (correct, count) in sorted(
            per_class.items(), key=lambda kv: (kv[1][0] / kv[1][1], -kv[1][1], kv[0])):
        print(f"  {correct}/{count}  {class_names[label]}")

    print(f"\nWrong predictions ({len(wrong)}):")
    for true, pred, conf, filename in wrong:
        print(f"  {true} -> {pred} ({conf:.1f}%) {filename}")

    if second_files is not None:
        second, second_skipped = predict_files(model, transform, [(p, None) for p in second_files])
        second_conf = [float(probs.max()) for _, _, probs in second]
        print("\nMax softmax confidence:")
        print_group(second_name, second_conf)
        print_group("leaf, correct", correct_conf)
        print_group("leaf, wrong", wrong_conf)
        if second_conf:
            for threshold in (0.80, 0.90):
                count = sum(c >= threshold for c in second_conf)
                print(f"  {second_name} with confidence >={threshold:.0%}: "
                      f"{count / len(second_conf):.1%} ({count}/{len(second_conf)})")
        print(f"  {second_name} unreadable images skipped: {second_skipped}")
    return wrong


def report_similarity(second_files, second_name):
    """Best cosine similarity of the second folder against v1/index, if it can be loaded."""
    print("\nBest cosine similarity (v1/index):")
    try:
        from retrieval.search import NearestSymptomSearch
        searcher = NearestSymptomSearch(INDEX_DIR)
    except Exception as exc:
        print(f"  skipped: retrieval/search.py cannot load v1/index ({type(exc).__name__}: {exc})")
        return
    best = []
    for path in second_files:
        try:
            image = read_image(path)
        except Exception:
            continue  # already reported above
        best.append(searcher.search(image, k=1)["best_similarity"])
    if best:
        p10, p50, p90 = np.percentile(best, [10, 50, 90])
        print(f"  {second_name}: n={len(best)}  p10={p10:.3f}  p50={p50:.3f}  p90={p90:.3f}")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the v1 model on field photos.")
    parser.add_argument("leaf_folder", type=Path)
    parser.add_argument("second_folder", type=Path, nargs="?")
    args = parser.parse_args()

    for folder in (args.leaf_folder, args.second_folder):
        if folder is not None and not folder.is_dir():
            parser.error(f"not a folder: {folder}")

    # Filenames may hold characters the Windows console cannot show.
    sys.stdout.reconfigure(errors="replace")

    class_names = json.loads(CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    class_index = {name: i for i, name in enumerate(class_names)}

    items = []
    for sub in sorted(p for p in args.leaf_folder.iterdir() if p.is_dir()):
        if sub.name not in class_index:
            print(f"WARNING: skipping folder not in class list: {sub.name}")
            continue
        items.extend((path, class_index[sub.name]) for path in files_in(sub))

    second_files = second_name = None
    if args.second_folder is not None:
        second_files = files_in(args.second_folder)
        second_name = "unsupported" if "unsupported" in args.second_folder.name else "non-leaf"

    model = load_model(len(class_names))

    wrong = []
    for variant, (description, transform) in VARIANTS.items():
        print(f"\n===== Variant {variant}: {description} =====")
        wrong.extend((variant, *row) for row in evaluate(
            model, transform, class_names, items, second_files, second_name))

    # Written even when empty, so a file from an earlier run is never left stale.
    with open(WRONG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["variant", "true", "predicted", "confidence_percent", "filename"])
        writer.writerows((v, t, p, f"{c:.2f}", n) for v, t, p, c, n in wrong)
    print(f"\nSaved wrong predictions to {WRONG_CSV.resolve()}")

    if second_files is not None:
        report_similarity(second_files, second_name)


if __name__ == "__main__":
    main()
