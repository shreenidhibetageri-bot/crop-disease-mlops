"""Pick demo photos for v1: which field_test classes the model gets right most reliably.

Usage:
    py -3.10 demo_candidates.py

Model loading and variant B preprocessing come from eval_v1.py. Writes demo_class_report.csv
(every class in classes.json, best accuracy first; classes without photos last) and
demo_candidates.csv (the most confident correct photos of each safe class).
"""

import csv
import json
import sys

sys.dont_write_bytecode = True

import eval_v1

FIELD_DIR = eval_v1.ROOT / "field_test"
REPORT_CSV = eval_v1.ROOT / "demo_class_report.csv"
CANDIDATES_CSV = eval_v1.ROOT / "demo_candidates.csv"
MIN_PHOTOS = 5
MIN_ACCURACY = 0.75
PHOTOS_PER_CLASS = 3
WEAKEST = 5


def main():
    sys.stdout.reconfigure(errors="replace")
    class_names = json.loads(eval_v1.CLASS_NAMES_PATH.read_text(encoding="utf-8"))
    class_index = {name: i for i, name in enumerate(class_names)}

    items = []
    for sub in sorted(p for p in FIELD_DIR.iterdir() if p.is_dir()):
        if sub.name not in class_index:
            print(f"WARNING: skipping folder not in class list: {sub.name}")
            continue
        items.extend((path, class_index[sub.name]) for path in eval_v1.files_in(sub))

    model = eval_v1.load_model(len(class_names))
    results, _ = eval_v1.predict_files(model, eval_v1.VARIANTS["B"][1], items)

    photos = [0] * len(class_names)
    correct = [[] for _ in class_names]  # (confidence, path) of each correct photo
    for path, label, probs in results:
        photos[label] += 1
        pred = int(probs.argmax())
        if pred == label:
            correct[label].append((float(probs[pred]), path))

    rows = []
    for i, name in enumerate(class_names):
        accuracy = len(correct[i]) / photos[i] if photos[i] else None
        mean = sum(c for c, _ in correct[i]) / len(correct[i]) if correct[i] else None
        rows.append((i, name, photos[i], len(correct[i]), accuracy, mean))
    rows.sort(key=lambda r: (r[4] is None, -(r[4] or 0), -r[2], r[1]))

    def percent(value):
        return "" if value is None else f"{value * 100:.2f}"

    with open(REPORT_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "photos", "top1_correct", "top1_accuracy_percent",
                         "mean_confidence_correct_percent"])
        writer.writerows((name, n, c, percent(a), percent(m)) for _, name, n, c, a, m in rows)

    safe = [r for r in rows if r[2] >= MIN_PHOTOS and r[4] >= MIN_ACCURACY]
    with open(CANDIDATES_CSV, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["class", "rank", "file", "confidence_percent"])
        for i, name, *_ in safe:
            best = sorted(correct[i], key=lambda c: (-c[0], c[1].name))[:PHOTOS_PER_CLASS]
            for rank, (confidence, path) in enumerate(best, 1):
                writer.writerow([name, rank, path.relative_to(eval_v1.ROOT), percent(confidence)])

    def show(title, selected):
        print(f"\n{title}")
        for _, name, n, c, accuracy, _ in selected:
            print(f"  {name}: {c}/{n} ({accuracy:.1%})")

    show(f"Safe demo classes (at least {MIN_PHOTOS} photos, top-1 {MIN_ACCURACY:.0%} or more): "
         f"{len(safe)}", safe)
    enough = [r for r in rows if r[2] >= MIN_PHOTOS]
    show(f"{WEAKEST} weakest classes with at least {MIN_PHOTOS} photos:",
         sorted(enough, key=lambda r: (r[4], -r[2], r[1]))[:WEAKEST])


if __name__ == "__main__":
    main()
