"""Evaluate the v0 crop disease model on a folder of field photos.

Usage:
    py -3.10 eval_field.py <leaf_folder> [<nonleaf_folder>]

<leaf_folder> holds one sub-folder per class, named exactly like a class in
models/class_names_v0.json. <nonleaf_folder> is a flat folder of non-leaf photos.
Wrong predictions are saved to field_eval_wrong.csv in the current directory.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf
from PIL import Image

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "crop_disease_model_v0.h5"
CLASS_NAMES_PATH = ROOT / "models" / "class_names_v0.json"
WRONG_CSV = Path("field_eval_wrong.csv")
BATCH_SIZE = 16


def preprocess(path):
    """Same steps as /predict in api/main.py: RGB, 224x224, divide by 255.

    v0 was trained with double scaling (the training generator divided by 255 and
    the model has its own 1/255 rescaling layer), so this division must be kept.
    """
    with Image.open(path) as im:
        image = im.convert("RGB").resize((224, 224))
    return np.array(image) / 255.0


def predict_files(model, items):
    """Predict (path, label) items in batches; unreadable images are skipped."""
    results, batch, kept = [], [], []

    def flush():
        if batch:
            probs = model.predict(np.stack(batch), verbose=0)
            results.extend((path, label, p) for (path, label), p in zip(kept, probs))
            batch.clear()
            kept.clear()

    for path, label in items:
        try:
            batch.append(preprocess(path))
        except Exception as exc:
            print(f"WARNING: skipping unreadable image {path}: {exc}")
            continue
        kept.append((path, label))
        if len(batch) == BATCH_SIZE:
            flush()
    flush()
    return results


def files_in(folder):
    return sorted(p for p in folder.iterdir() if p.is_file())


def print_group(name, values):
    if not values:
        print(f"  {name}: n=0")
        return
    a = np.array(values) * 100
    print(f"  {name}: n={len(a)}  min={a.min():.1f}%  median={np.median(a):.1f}%  "
          f"p90={np.percentile(a, 90):.1f}%  max={a.max():.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Evaluate the v0 model on field photos.")
    parser.add_argument("leaf_folder", type=Path)
    parser.add_argument("nonleaf_folder", type=Path, nargs="?")
    args = parser.parse_args()

    for folder in (args.leaf_folder, args.nonleaf_folder):
        if folder is not None and not folder.is_dir():
            parser.error(f"not a folder: {folder}")

    # Filenames may hold characters the Windows console cannot show.
    sys.stdout.reconfigure(errors="replace")

    with open(CLASS_NAMES_PATH, encoding="utf-8") as f:
        raw = json.load(f)
    class_names = [raw[str(i)] for i in range(len(raw))]
    class_index = {name: i for i, name in enumerate(class_names)}

    items = []
    for sub in sorted(p for p in args.leaf_folder.iterdir() if p.is_dir()):
        if sub.name not in class_index:
            print(f"WARNING: skipping folder not in class list: {sub.name}")
            continue
        items.extend((path, class_index[sub.name]) for path in files_in(sub))

    model = tf.keras.models.load_model(MODEL_PATH, compile=False)

    results = predict_files(model, items)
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
    print(f"Top-1 accuracy: {top1 / total * 100:.2f}% ({top1}/{total})")
    print(f"Top-3 accuracy: {top3 / total * 100:.2f}% ({top3}/{total})")

    print("\nPer class (worst first):")
    for label, (correct, count) in sorted(
            per_class.items(), key=lambda kv: (kv[1][0] / kv[1][1], -kv[1][1], kv[0])):
        print(f"  {correct}/{count}  {class_names[label]}")

    print(f"\nWrong predictions ({len(wrong)}):")
    for true, pred, conf, filename in wrong:
        print(f"  {true} -> {pred} ({conf:.1f}%) {filename}")

    # Written even when empty, so a file from an earlier run is never left stale.
    with open(WRONG_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true", "predicted", "confidence_percent", "filename"])
        writer.writerows((t, p, f"{c:.2f}", n) for t, p, c, n in wrong)
    print(f"\nSaved wrong predictions to {WRONG_CSV.resolve()}")

    if args.nonleaf_folder is not None:
        nonleaf = predict_files(model, [(p, None) for p in files_in(args.nonleaf_folder)])
        nonleaf_conf = [float(probs.max()) for _, _, probs in nonleaf]
        print("\nMax softmax confidence:")
        print_group("non-leaf", nonleaf_conf)
        print_group("leaf, correct", correct_conf)
        print_group("leaf, wrong", wrong_conf)
        if nonleaf_conf:
            for threshold in (0.80, 0.90):
                count = sum(c >= threshold for c in nonleaf_conf)
                print(f"  non-leaf with confidence >={threshold:.0%}: "
                      f"{count / len(nonleaf_conf):.1%} ({count}/{len(nonleaf_conf)})")


if __name__ == "__main__":
    main()
