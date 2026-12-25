# train_letter_model.py
# Letter model for SignPath, from the Kaggle Alphabet dataset (29 classes,
# ~3,000 photos each). Only A-Z are learned (space / del / nothing are skipped).
# Features: MediaPipe Hands, 63 wrist-relative numbers, the same as FingerFlow.
# Writes models\letters.joblib. Double-click train_letter_model.bat to run.
#
# Shortcut: if FingerFlow's models\hand_landmark_knn_3000.joblib is found next to this
# folder, its already-extracted Kaggle features are reused (takes seconds, not an hour).

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import joblib  # noqa: E402
import numpy as np  # noqa: E402
from sklearn.metrics import accuracy_score  # noqa: E402
from sklearn.model_selection import train_test_split  # noqa: E402
from sklearn.neighbors import KNeighborsClassifier  # noqa: E402

from app.pick_folder import ask_folder  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "models", "letters.joblib")
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
EXT = (".jpg", ".jpeg", ".png", ".bmp")
FINGERFLOW_FEATURES = [
    os.path.join(os.path.dirname(HERE), "asl-service", "models", "hand_landmark_knn_3000.joblib"),
    os.path.join(os.path.dirname(HERE), "asl-service", "models", "hand_landmark_knn_3000.joblib_off"),
    os.path.join(HERE, "models", "hand_landmark_knn_3000.joblib"),
]


def letter_root(folder, depth=4):
    subs = {d.upper() for d in os.listdir(folder) if os.path.isdir(os.path.join(folder, d))}
    if sum(1 for l in LETTERS if l in subs) >= 20:
        return folder
    if depth:
        for d in sorted(os.listdir(folder)):
            p = os.path.join(folder, d)
            if os.path.isdir(p) and "test" not in d.lower():
                found = letter_root(p, depth - 1)
                if found:
                    return found
    return None


def extract(root, per_class):
    import cv2
    import mediapipe as mp
    hands = mp.solutions.hands.Hands(static_image_mode=True, max_num_hands=1, min_detection_confidence=0.5)
    X, y = [], []
    for letter in LETTERS:
        sub = next((os.path.join(root, d) for d in os.listdir(root) if d.upper() == letter), None)
        if not sub:
            print(f"  {letter}: folder missing")
            continue
        files = sorted(f for f in os.listdir(sub) if f.lower().endswith(EXT))
        step = max(1, len(files) // per_class)
        found, t0 = 0, time.time()
        for f in files[::step][:per_class]:
            img = cv2.imread(os.path.join(sub, f))
            if img is None:
                continue
            res = hands.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            if not res.multi_hand_landmarks:
                continue
            pts = np.array([[p.x, p.y, p.z] for p in res.multi_hand_landmarks[0].landmark])
            pts[:, :2] -= pts[0, :2]
            scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
            if scale > 1e-6:
                pts[:, :2] /= scale
            X.append(pts.flatten())
            y.append(letter)
            found += 1
        print(f"  {letter}: hand found in {found} images ({time.time() - t0:.0f} s)", flush=True)
    hands.close()
    return np.array(X), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dataset", nargs="?", default=None)
    ap.add_argument("--per-class", type=int, default=800, help="photos read per letter")
    args = ap.parse_args()
    if os.path.exists(OUT):
        sys.exit(f"{OUT} already exists. Rename or delete it to train again.")

    folder = ask_folder(args.dataset, "letters_folder.txt", "Kaggle Alphabet dataset (29 classes)")
    root = letter_root(folder)
    if not root:
        sys.exit("Could not find the A, B, C ... folders inside that folder.")
    print("Letter folders found in:", root)

    X = y = None
    reuse = next((p for p in FINGERFLOW_FEATURES if os.path.exists(p)), None)
    if reuse and input(f"Found FingerFlow's Kaggle features:\n  {reuse}\nReuse them (seconds instead of "
                       f"minutes)? Press Enter for yes, or type n: ").strip().lower() != "n":
        knn = joblib.load(reuse)["knn"]
        X = knn._fit_X
        y = np.array([str(c).strip().upper() for c in knn.classes_[knn._y]])
        keep = np.isin(y, LETTERS)
        X, y = X[keep], y[keep]
        source = "Kaggle Alphabet dataset (features reused from FingerFlow)"
    if X is None:
        print(f"Reading up to {args.per_class} photos per letter (about {args.per_class * 26 * 0.02 / 60:.0f}-"
              f"{args.per_class * 26 * 0.05 / 60:.0f} minutes)...")
        X, y = extract(root, args.per_class)
        source = "Kaggle Alphabet dataset"
    if len(X) == 0:
        sys.exit("No hands were found in the photos.")

    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=42)
    test = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1).fit(Xtr, ytr)
    acc = float(accuracy_score(yte, test.predict(Xte)))
    print(f"\nHeld-out test accuracy on dataset photos: {acc * 100:.1f}%  ({len(X):,} samples)")
    print("Live webcam accuracy will be lower: the dataset's hands and lighting differ from yours.")
    knn = KNeighborsClassifier(n_neighbors=5, weights="distance", n_jobs=-1).fit(X, y)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    joblib.dump({"knn": knn, "aspect_correct": True, "test_accuracy": acc, "source": source}, OUT)
    print("Saved letter model to:", OUT)


if __name__ == "__main__":
    main()
