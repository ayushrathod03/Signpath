# train_full_word_model.py
# Step 2 of the FULL word-sign model: trains a neural network (multi-layer perceptron)
# on every sign that extract_word_features.py has read. Uses the official Microsoft Citizen dataset
# train / val / test split, so the test signers are never seen in training.
# Writes models\word_sign_full.joblib. Your fingerspelling model is not touched.
#
#   python train_full_word_model.py "C:\path\to\Citizen_dataset"  [--min-videos 3] [--mirror]

import argparse
import os
import sys
import time
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib  # noqa: E402
import numpy as np  # noqa: E402

from app.pick_folder import ask_dataset_folder  # noqa: E402
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from app.word_signs import FEATURE_VERSION, SEQ_LEN, mirror_frames, sequence_vector  # noqa: E402
from train_word_model import cache_name, find_files, norm, read_split  # noqa: E402

OUT_MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "word_sign_full.joblib")


def load(rows, videos):
    X, y = [], []
    for v, g, _ in rows:
        src = videos.get(os.path.basename(v).lower())
        if not src:
            continue
        path = cache_name(src)
        if os.path.exists(path):
            frames = np.load(path)
            if frames.ndim == 2 and len(frames) >= 3:
                X.append(frames)
                y.append(norm(g))
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default=None)
    ap.add_argument("--min-videos", type=int, default=3, help="skip signs with fewer training videos")
    ap.add_argument("--mirror", action="store_true", help="add left/right mirrored copies (needs 2x memory)")
    ap.add_argument("--hidden", default="512,256", help="hidden layer sizes")
    ap.add_argument("--epochs", type=int, default=60)
    args = ap.parse_args()
    args.dataset = ask_dataset_folder(args.dataset)
    if os.path.exists(OUT_MODEL):
        sys.exit(f"{OUT_MODEL} already exists. Rename or delete it first.")

    print("Loading the features saved by extract_word_features.py ...")
    csvs, videos = find_files(args.dataset)
    if "train.csv" not in csvs:
        sys.exit("No train.csv found. Choose the Microsoft Citizen dataset folder that has the 'splits' folder inside.")
    tr = read_split(csvs["train.csv"]) + (read_split(csvs["val.csv"]) if "val.csv" in csvs else [])
    te = read_split(csvs["test.csv"]) if "test.csv" in csvs else []
    Xtr, ytr = load(tr, videos)
    Xte, yte = load(te, videos)
    counts = Counter(ytr)
    keep = {s for s, c in counts.items() if c >= args.min_videos}
    Xtr = [x for x, s in zip(Xtr, ytr) if s in keep]
    ytr = [s for s in ytr if s in keep]
    test_pairs = [(x, s) for x, s in zip(Xte, yte) if s in keep]
    print(f"Training videos: {len(ytr):,}   signs: {len(keep):,}   test videos: {len(test_pairs):,}")
    if len(keep) < 2:
        sys.exit("Not enough data yet. Run extract_word_features.bat first (it can be resumed).")

    X = np.asarray([sequence_vector(f) for f in Xtr], dtype=np.float32)
    y = np.asarray(ytr)
    if args.mirror:
        X = np.vstack([X, np.asarray([sequence_vector(mirror_frames(f)) for f in Xtr], dtype=np.float32)])
        y = np.concatenate([y, y])

    # Labels as numbers (sklearn's early stopping needs numeric labels); names saved alongside.
    labels = np.array(sorted(keep))
    y = np.searchsorted(labels, y)
    hidden = tuple(int(h) for h in args.hidden.split(","))
    model = Pipeline([
        ("scale", StandardScaler()),
        ("mlp", MLPClassifier(hidden_layer_sizes=hidden, batch_size=256, learning_rate_init=1e-3,
                              alpha=1e-4, max_iter=args.epochs, early_stopping=True,
                              validation_fraction=0.1, n_iter_no_change=6, verbose=True,
                              random_state=42)),
    ])
    t0 = time.time()
    model.fit(X, y)
    print(f"Training took {(time.time() - t0) / 60:.1f} minutes")

    top1 = top5 = None
    if test_pairs:
        Xt = np.asarray([sequence_vector(p[0]) for p in test_pairs], dtype=np.float32)
        yt = np.asarray([p[1] for p in test_pairs])
        proba = model.predict_proba(Xt)
        classes = labels[model.classes_]
        order = np.argsort(-proba, axis=1)[:, :5]
        top1 = float(np.mean(classes[order[:, 0]] == yt))
        top5 = float(np.mean([t in classes[o] for t, o in zip(yt, order)]))
        print(f"\nTest signers (never seen in training): top-1 accuracy {top1 * 100:.1f}%, "
              f"top-5 accuracy {top5 * 100:.1f}%  over {len(keep):,} signs")

    # one example video per sign for the learning page (test signers first)
    examples = {}
    for v, g, _ in te + tr:
        g = norm(g)
        src = videos.get(os.path.basename(v).lower())
        if g in keep and g not in examples and src:
            examples[g] = src
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    joblib.dump({"model": model, "examples": examples, "signs": labels.tolist(), "labels": labels.tolist(), "seq_len": SEQ_LEN, "kind": "mlp", "feature_version": FEATURE_VERSION,
                 "test_accuracy": top1, "test_top5": top5, "train_videos": len(ytr),
                 "source": "Microsoft Citizen dataset (full)"}, OUT_MODEL)
    print("Saved full word-sign model to:", OUT_MODEL)


if __name__ == "__main__":
    main()
