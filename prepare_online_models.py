# prepare_online_models.py
# Makes the small model files for the online version (docs/models) from the trained
# models in models/. Double-click prepare_online_models.bat to run.
#
#   * Letters: the same KNN model, with its hand measurements stored in fewer bytes.
#   * Words: logistic regression trained again on the samples stored in the word model.
#     Its file holds only learned weights, so nothing recorded from a dataset video is
#     published. Its accuracy is the one train_word_model.py measured on the test signers.
#
# Writes docs/models/ and signpath_online_models.zip (the same three files).

import base64
import json
import os
import sys
import zipfile

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = os.path.join(HERE, "models")
OUT = os.path.join(HERE, "docs", "models")
ZIP = os.path.join(HERE, "signpath_online_models.zip")
WORD_FEATURES = 16 * (2 * 66 + 4)


def load(name):
    path = os.path.join(MODELS, name)
    if not os.path.exists(path):
        sys.exit(f"Not found: {path}\nPut this file in the SignPath folder that has your trained models, then run it again.")
    return joblib.load(path)


def letters():
    art = load("letters.joblib")
    knn = art["knn"]
    X = np.asarray(knn._fit_X)
    names = np.array([str(c).strip().upper() for c in knn.classes_])[knn._y]
    keep = np.isin(names, [chr(c) for c in range(65, 91)])
    X, names = X[keep], names[keep]
    classes, y = np.unique(names, return_inverse=True)
    small = X.astype("<f2")

    rng = np.random.default_rng(0)
    probe = X[rng.choice(len(X), min(1000, len(X)), replace=False)]
    probe = probe + rng.normal(0, 0.03, probe.shape)
    k = int(knn.n_neighbors)
    online = KNeighborsClassifier(k, weights="distance").fit(small.astype(np.float32), classes[y])
    same = np.mean(online.predict(probe) == [str(p).strip().upper() for p in knn.predict(probe)])
    print(f"Letters: {len(X):,} samples, {len(classes)} letters, same answer as the full model on {same * 100:.1f}% of 1,000 checks")
    with open(os.path.join(OUT, "letters.bin"), "wb") as f:
        f.write(small.tobytes() + y.astype(np.uint8).tobytes())
    return {"classes": classes.tolist(), "samples": len(X), "features": X.shape[1], "k": k,
            "aspect_correct": bool(art.get("aspect_correct", True)), "test_accuracy": art.get("test_accuracy")}


def logreg():
    return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(C=0.5, max_iter=3000))])


def video_groups(X, y):
    """The stored samples come in equal blocks, one per video: the original first, then
    its mirrored copy, then small variations. Finds the block size, or None."""
    from_mirror = X.reshape(len(X), 16, -1)[:, :, [63, 64, 65, 129, 130, 131]].copy()
    m = from_mirror[:, :, [3, 4, 5, 0, 1, 2]]
    m[:, :, [0, 3]] *= -1
    is_start = np.all(np.isclose(m[:-1], from_mirror[1:], atol=1e-4), axis=(1, 2))
    for size in range(3, 41):
        if len(X) % size == 0 and is_start[::size].all() and np.all(y[::size] == y[size - 1::size]):
            return size
    return None


def not_sure_limit(X, y, size):
    """Same rule as train_word_model.py, measured on videos left out of the fit."""
    groups = np.arange(len(X)) // size
    conf, right = [], []
    for train, test in GroupKFold(3).split(X, y, groups):
        model = logreg().fit(X[train], y[train])
        first = test[test % size == 0]
        P = (model.predict_proba(X[first]) + model.predict_proba(X[first + 1])) / 2
        conf.append(P.max(axis=1))
        right.append(model.classes_[P.argmax(axis=1)] == y[first])
    conf, right = np.concatenate(conf), np.concatenate(right)
    best = 0.0
    for t in np.round(np.arange(0.0, 0.81, 0.02), 2):
        kept = conf >= t
        if kept.mean() < 0.8:
            break
        best = t
        if right[kept].mean() >= 0.95:
            break
    return float(best)


def words():
    art = load("word_sign_knn.joblib")
    if "X" not in art or art.get("feature_version") != 2:
        sys.exit("The word model was made by an older version. Run train_word_model.bat once, then run this again.")
    X, y = np.asarray(art["X"], dtype=np.float32), np.asarray(art["y"]).astype(str)
    if X.shape[1] != WORD_FEATURES:
        sys.exit(f"Unexpected word features: {X.shape}")
    print(f"Words: {len(X):,} samples, {len(np.unique(y))} signs. Training takes a few minutes, please wait...", flush=True)
    size = video_groups(X, y)
    limit = not_sure_limit(X, y, size) if size else 0.0
    model = logreg().fit(X, y)
    scale, clf = model.named_steps["scale"], model.named_steps["clf"]
    rows = {r["model"]: r for r in art.get("comparison") or []}
    score = rows.get("Logistic regression + averaging") or rows.get("Logistic regression") or {}
    print(f"Words: accuracy on test signers {score.get('test')}, top 3 {score.get('test_top3')}, 'not sure' limit {limit}")
    pack = lambda a: base64.b64encode(np.asarray(a, dtype="<f4").tobytes()).decode()  # noqa: E731
    return {"signs": clf.classes_.tolist(), "min_share": limit, "test_accuracy": score.get("test"),
            "test_top3": score.get("test_top3"), "mean": pack(scale.mean_), "scale": pack(scale.scale_),
            "coef": pack(clf.coef_), "intercept": pack(clf.intercept_)}


def main():
    os.makedirs(OUT, exist_ok=True)
    for name, make in (("letters.json", letters), ("words.json", words)):
        info = make()
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as f:
            json.dump(info, f)
    with zipfile.ZipFile(ZIP, "w", zipfile.ZIP_DEFLATED) as z:
        for name in ("letters.bin", "letters.json", "words.json"):
            z.write(os.path.join(OUT, name), name)
    print(f"\nDone: {ZIP} ({os.path.getsize(ZIP) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
