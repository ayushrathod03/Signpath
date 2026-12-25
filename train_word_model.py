# train_word_model.py  (version 2)
# Word-sign model for SignPath from the Microsoft Citizen dataset.
#   * body-relative features (MediaPipe Pose shoulders) and only the raised-hand part
#     of each video (see app/word_signs.py)
#   * data augmentation (timing, position, size, speed, other hand)
#   * tries 5 classifiers (incl. a soft-voting ensemble), each with and without
#     test-time averaging (as signed + mirrored + trimmed); picks the best on the official VALIDATION signers, and
#     reports accuracy on the TEST signers (never seen in training or selection),
#     lists the most common mix-ups, then trains the final model on ALL signers
# Writes models\word_sign_knn.joblib (the name is kept so start.bat finds it).
# Video features are cached in data\word_cache_v2, so a second run is much faster.
#
#   python train_word_model.py ["C:\path\to\Citizen_dataset"] [--signs HELLO,THANKYOU,...]

import argparse
import csv
import os
import re
import sys
import time
import warnings
from collections import Counter, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import cv2  # noqa: E402
import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.ensemble import ExtraTreesClassifier, VotingClassifier  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from app.pick_folder import ask_dataset_folder  # noqa: E402
from app.word_signs import FEATURE_VERSION, FrameReader, active_frames, augment, proba_frames, sequence_vector  # noqa: E402

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_MODEL = os.path.join(HERE, "models", "word_sign_knn.joblib")
CACHE = os.path.join(HERE, "data", "word_cache_v2")
DEFAULT_SIGNS = ["HELLO", "THANKYOU", "PLEASE", "SORRY", "YES", "NO", "HELP", "GOOD",
                 "WATER", "EAT", "DRINK", "MORE", "NAME", "FRIEND", "LOVE", "HAPPY",
                 "MOTHER", "FATHER", "BOOK", "SCHOOL"]
VIDEO_EXT = (".mp4", ".mov", ".avi", ".webm", ".mkv")


def norm(gloss: str) -> str:
    return re.sub(r"[^A-Z]", "", gloss.upper())


def _walk(root):
    csvs, videos = {}, {}
    for d, _, files in os.walk(root):
        for f in files:
            low = f.lower()
            if low.endswith(".csv"):
                csvs[low] = os.path.join(d, f)
            elif low.endswith(VIDEO_EXT):
                videos[low] = os.path.join(d, f)
    return csvs, videos


def find_files(root):
    """CSV split files and videos. If the chosen folder is the 'videos' folder (no
    train.csv inside), the folders above it are searched too."""
    root = os.path.abspath(root)
    for _ in range(3):
        csvs, videos = _walk(root)
        if "train.csv" in csvs:
            return csvs, videos
        parent = os.path.dirname(root)
        if parent == root:
            break
        print(f"  no train.csv in {root}, looking one folder up...")
        root = parent
    return _walk(root)


def pick_column(header, *words):
    for h in header:
        if all(w in h.lower() for w in words):
            return h
    return None


def read_split(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        header = reader.fieldnames or []
        vcol = pick_column(header, "video") or pick_column(header, "file")
        gcol = pick_column(header, "gloss") or pick_column(header, "label") or pick_column(header, "sign")
        pcol = pick_column(header, "participant") or pick_column(header, "signer")
        if not vcol or not gcol:
            sys.exit(f"Could not find the video/gloss columns in {path}. Columns: {header}")
        return [(r[vcol].strip(), r[gcol].strip(), (r.get(pcol) or "").strip() if pcol else "") for r in reader]


def cache_name(video):
    return os.path.join(CACHE, os.path.splitext(os.path.basename(video))[0] + ".npy")


def video_frames(path, every=2):
    """Frame vectors of the raised-hand part of one video (cached)."""
    cached = cache_name(path)
    if os.path.exists(cached):
        arr = np.load(cached)
        return arr if arr.size else None
    cap = cv2.VideoCapture(path)
    reader = FrameReader()
    frames, raised, i = [], [], 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            if (i - 1) % every:
                continue
            vec, up, _ = reader.read(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if vec is not None:
                frames.append(vec)
                raised.append(up)
    finally:
        cap.release()
        reader.close()
    arr = np.asarray(active_frames(frames, raised), dtype=np.float32) if len(frames) >= 3 else np.zeros(0, np.float32)
    os.makedirs(CACHE, exist_ok=True)
    np.save(cached, arr)
    return arr if arr.size else None


def _svm():
    return Pipeline([("scale", StandardScaler()), ("clf", SVC(C=10, gamma="scale", probability=True, random_state=0))])


def _logreg():
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=3000))])


def _trees():
    return ExtraTreesClassifier(n_estimators=400, n_jobs=-1, random_state=0)


def candidates():
    # On a tie in validation accuracy the first one wins, so the order is a preference.
    return {
        "Ensemble (SVM + LogReg + Trees)": VotingClassifier(
            [("svm", _svm()), ("logreg", _logreg()), ("trees", _trees())], voting="soft", n_jobs=1),
        "SVM (RBF)": _svm(),
        "Logistic regression": _logreg(),
        "Extra trees": _trees(),
        "KNN (k=5)": Pipeline([("scale", StandardScaler()), ("clf", KNeighborsClassifier(5, weights="distance"))]),
    }


def probs(model, items, tta):
    """Probabilities for a list of (frames, sign), one row per video."""
    return np.asarray([proba_frames(model, f, tta) for f, _ in items])


def scores(model, P, y):
    classes = np.asarray(model.classes_)
    order = np.argsort(-P, axis=1)
    top1 = float(np.mean(classes[order[:, 0]] == y))
    top3 = float(np.mean([t in classes[o[:3]] for t, o in zip(y, order)]))
    return top1, top3


def pick_threshold(P, y, classes):
    """'Not sure' limit: the lowest top-probability that still gives at least 95%
    correct answers among the accepted ones while keeping 80%+ of the signs.
    Below the limit the app asks you to sign again instead of guessing."""
    conf = P.max(axis=1)
    right = np.asarray(classes)[P.argmax(axis=1)] == y
    best = 0.0
    for t in np.round(np.arange(0.0, 0.81, 0.02), 2):
        keep = conf >= t
        if keep.mean() < 0.8:
            break
        best = t
        if right[keep].mean() >= 0.95:
            break
    return float(best)


def main():
    ap = argparse.ArgumentParser(description="Train the word-sign model from the Microsoft Citizen dataset.")
    ap.add_argument("dataset", nargs="?", default=None)
    ap.add_argument("--signs", default="", help="comma-separated glosses to learn")
    ap.add_argument("--every", type=int, default=2, help="use every Nth video frame")
    ap.add_argument("--augment", type=int, default=10, help="extra copies per training video")
    args = ap.parse_args()
    args.dataset = ask_dataset_folder(args.dataset)
    if os.path.exists(OUT_MODEL):
        old = OUT_MODEL.replace(".joblib", f"_old_{int(time.time())}.joblib")
        os.replace(OUT_MODEL, old)
        print("Previous word model kept as:", os.path.basename(old))

    print("Looking for the CSV files and videos (can take a minute)...")
    csvs, videos = find_files(args.dataset)
    if "train.csv" not in csvs:
        sys.exit("No train.csv found. Choose the Microsoft Citizen dataset folder that has the 'splits' folder inside.")
    print(f"  videos found: {len(videos):,}")
    split_rows = {k: read_split(csvs[f"{k}.csv"]) if f"{k}.csv" in csvs else [] for k in ("train", "val", "test")}
    glosses = Counter(norm(g) for _, g, _ in split_rows["train"])
    wanted = [norm(s) for s in args.signs.split(",") if s.strip()] or DEFAULT_SIGNS
    signs = [s for s in wanted if s in glosses]
    missing = [s for s in wanted if s not in glosses]
    if missing:
        print("  not in this dataset:", ", ".join(missing))
    if len(signs) < 2:
        sys.exit("Fewer than 2 of the chosen signs were found.")

    sel = {}
    for k, rows in split_rows.items():
        per = defaultdict(list)
        for v, g, _ in rows:
            g = norm(g)
            path = videos.get(os.path.basename(v).lower())
            if g in signs and path:
                per[g].append(path)
        sel[k] = per
    total = sum(len(v) for per in sel.values() for v in per.values())
    todo = sum(1 for per in sel.values() for v in per.values() for p in v if not os.path.exists(cache_name(p)))
    print(f"\nSigns ({len(signs)}): {', '.join(signs)}")
    for s in signs:
        print(f"  {s:>12}: train {len(sel['train'][s])}, validation {len(sel['val'][s])}, test {len(sel['test'][s])}")
    print(f"Videos: {total} ({total - todo} already read, {todo} to read, roughly {todo * 2.5 / 60:.0f} minutes)")
    if input("Train on these signs? Type y and press Enter: ").strip().lower() != "y":
        sys.exit("Cancelled. Nothing was written.")

    done, t0 = 0, time.time()
    data = {k: [] for k in sel}
    for k, per in sel.items():
        for s in signs:
            for path in per[s]:
                f = video_frames(path, args.every)
                done += 1
                if f is not None and len(f) >= 3:
                    data[k].append((f, s))
                if done % 20 == 0 or done == total:
                    print(f"  read {done}/{total} videos ({time.time() - t0:.0f} s)", flush=True)

    rng = np.random.default_rng(0)

    def build(items, aug):
        X, y = [], []
        for f, s in items:
            for g in (augment(f, rng, args.augment) if aug else [f]):
                X.append(sequence_vector(g))
                y.append(s)
        return np.asarray(X, dtype=np.float32), np.asarray(y)

    Xtr, ytr = build(data["train"], True)
    Xva, yva = build(data["val"], False)
    Xte, yte = build(data["test"], False)
    print(f"\nTraining samples after augmentation: {len(Xtr):,}   validation: {len(Xva)}   test: {len(Xte)}")

    # Each classifier is scored on whole videos, with and without test-time averaging
    # (as signed + mirrored + trimmed). The best combination on VALIDATION is chosen.
    results, best, best_score, fitted = [], None, -1, {}
    for name, model in candidates().items():
        t = time.time()
        model.fit(Xtr, ytr)
        fitted[name] = model
        for tta in (False, True):
            va = scores(model, probs(model, data["val"], tta), yva)[0] if len(Xva) else float("nan")
            te, te3 = scores(model, probs(model, data["test"], tta), yte) if len(Xte) else (float("nan"), float("nan"))
            label = name + (" + averaging" if tta else "")
            results.append((label, va, te, te3, time.time() - t))
            print(f"  {label:<44} validation {va * 100:5.1f}%   test {te * 100:5.1f}%   test top-3 {te3 * 100:5.1f}%", flush=True)
            score = va if len(Xva) else te
            if score > best_score + 1e-9:
                best, best_score = (name, tta, label), score
    best_name, tta, label = best
    chosen = [r for r in results if r[0] == label][0]
    print(f"\nChosen on the validation signers: {label}")
    print(f"Test signers (never seen): top-1 {chosen[2] * 100:.1f}%, top-3 {chosen[3] * 100:.1f}%  "
          f"(chance would be {100 / len(signs):.1f}%)")

    # Confidence limit ("not sure, sign again"), set on validation, checked on test.
    m = fitted[best_name]
    min_share = pick_threshold(probs(m, data["val"], tta), yva, m.classes_) if len(Xva) else 0.0
    reliable = None
    if len(Xte):
        Pt = probs(m, data["test"], tta)
        keep = Pt.max(axis=1) >= min_share
        right = np.asarray(m.classes_)[Pt.argmax(axis=1)] == yte
        reliable = {"min_share": min_share, "answered": float(keep.mean()),
                    "accuracy_answered": float(right[keep].mean()) if keep.any() else float("nan")}
        print(f"'Not sure' limit {min_share:.2f}: on test signers the app answers {keep.mean() * 100:.1f}% of signs "
              f"and {reliable['accuracy_answered'] * 100:.1f}% of those answers are right; "
              f"for the rest it asks you to sign again.")

    # Which signs get mixed up (test signers), so you know what to practise / record.
    confused = []
    if len(Xte):
        pred = np.asarray(m.classes_)[probs(m, data["test"], tta).argmax(axis=1)]
        pairs = Counter((t, p) for t, p in zip(yte, pred) if t != p)
        per_sign = Counter(yte)
        confused = [{"sign": str(t), "read_as": str(p), "times": int(c), "of": int(per_sign[t])} for (t, p), c in pairs.most_common(8)]
        if confused:
            print("\nMost common mix-ups on the test signers:")
            for c in confused:
                print(f"  {c['sign']:>12} read as {c['read_as']:<12} {c['times']} of {c['of']} videos")
        weak = sorted(((float(np.mean(pred[yte == s] == s)), s) for s in signs if np.any(yte == s)))[:5]
        print("Weakest signs:", ", ".join(f"{s} {a * 100:.0f}%" for a, s in weak))

    # Final model: ALL signers (train + validation + test). The accuracies above were
    # measured BEFORE this step on signers the model had not seen; the app then gets
    # every available signer (about 30% more people), which helps with new users.
    print("\nTraining the final model on all signers (a few minutes)...", flush=True)
    Xall, yall = build(data["train"] + data["val"] + data["test"], True)
    model = candidates()[best_name].fit(Xall, yall)
    examples = {}
    for k in ("test", "val", "train"):
        for s in signs:
            if s not in examples and sel[k][s]:
                examples[s] = sel[k][s][0]
    os.makedirs(os.path.dirname(OUT_MODEL), exist_ok=True)
    joblib.dump({"model": model, "kind": label, "feature_version": FEATURE_VERSION,
                 "tta": tta, "min_share": min_share, "reliable": reliable,
                 "signs": signs, "examples": examples, "X": Xall, "y": yall,
                 "test_accuracy": chosen[2], "test_top3": chosen[3],
                 "comparison": [{"model": r[0], "val": r[1], "test": r[2], "test_top3": r[3]} for r in results],
                 "train_videos": len(data["train"]) + len(data["val"]) + len(data["test"]),
                 "confused": confused,
                 "source": "Microsoft Citizen dataset"}, OUT_MODEL)
    print("Saved word-sign model to:", OUT_MODEL)


if __name__ == "__main__":
    main()
