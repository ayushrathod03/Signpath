"""SignPath: a sign-language LEARNING app (separate from FingerFlow).

Two models, two datasets:
  * Letters  - KNN on hand landmarks, trained on the Kaggle Alphabet dataset
               (29 classes, ~3,000 photos each) by train_letter_model.py.
               Live checking uses the same voting as FingerFlow: 11 frames,
               80% agreement, release after 5 frames without a hand.
  * Words    - whole-word signs from the Microsoft Citizen dataset videos, trained by
               train_word_model.py (20 signs) or extract_word_features.py +
               train_full_word_model.py (all signs). See app/word_signs.py.

Run with start.bat, then open http://127.0.0.1:8000
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from app import word_signs as WS
from app.refit import fit_model, single_thread

BASE_DIR = Path(__file__).resolve().parent.parent
WEB_DIR = BASE_DIR / "web"
DATA_DIR = BASE_DIR / "data"
LETTER_MODEL_PATH = BASE_DIR / "models" / "letters.joblib"
_WORD_FULL = BASE_DIR / "models" / "word_sign_full.joblib"
WORD_MODEL_PATH = _WORD_FULL if _WORD_FULL.exists() else BASE_DIR / "models" / "word_sign_knn.joblib"

BUFFER_SIZE = 11
CONFIRM_THRESHOLD = 0.8
RELEASE_FRAMES = 5
MIN_DETECTION_CONFIDENCE = 0.3
MIN_TRACKING_CONFIDENCE = 0.5
LETTERS = [chr(c) for c in range(ord("A"), ord("Z") + 1)]
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

# ---------------- LETTER MODEL (Kaggle Alphabet dataset) ----------------
LETTER_KNN = None
ASPECT = True
LETTER_INFO: dict = {"ready": False, "letters": [], "error": None}
if LETTER_MODEL_PATH.exists():
    try:
        art = joblib.load(LETTER_MODEL_PATH)
        LETTER_KNN = art["knn"]
        ASPECT = bool(art.get("aspect_correct", True))
        LETTER_INFO = {
            "ready": True, "error": None,
            "letters": sorted({str(c).strip().upper() for c in LETTER_KNN.classes_
                               if len(str(c).strip()) == 1 and str(c).strip().isalpha()}),
            "samples": int(len(LETTER_KNN._fit_X)),
            "test_accuracy": art.get("test_accuracy"),
            "source": str(art.get("source", "Kaggle Alphabet dataset")).replace("ASL ", "").replace("Alphabet (", "Alphabet dataset ("),
        }
        print(f"Letter model: {LETTER_INFO['samples']:,} samples, letters {''.join(LETTER_INFO['letters'])}")
    except Exception as error:  # noqa: BLE001
        LETTER_INFO["error"] = f"Could not load {LETTER_MODEL_PATH.name}: {error}"
else:
    LETTER_INFO["error"] = "No letter model yet. Double-click train_letter_model.bat."

# ---------------- WORD MODEL (Microsoft Citizen dataset) ----------------
WORD_MODEL = None
WORD_LABELS = None
WORD_INFO: dict = {"ready": False, "signs": [], "error": None}
WORD_EXAMPLES: dict[str, str] = {}
WORD_BASE: dict = {}
WORD_TTA = False        # average over as-signed / mirrored / trimmed views (set by training)
WORD_MIN_SHARE = 0.0    # below this top probability the app says "not sure, sign again"
if WORD_MODEL_PATH.exists():
    try:
        wm = joblib.load(WORD_MODEL_PATH)
        if wm.get("feature_version", 1) != WS.FEATURE_VERSION:
            raise RuntimeError("this word model was made by an older version. Double-click "
                               "train_word_model.bat again (it keeps the old file)")
        WORD_MODEL, WORD_LABELS = single_thread(wm["model"]), wm.get("labels")
        WORD_BASE = wm
        WORD_TTA = bool(wm.get("tta", False))
        WORD_MIN_SHARE = float(wm.get("min_share", 0.0) or 0.0)
        WORD_EXAMPLES = wm.get("examples", {})
        WORD_INFO = {"ready": True, "error": None, "signs": list(wm["signs"]),
                     "kind": wm.get("kind"), "comparison": wm.get("comparison"),
                     "test_top3": wm.get("test_top3"), "teachable": "X" in wm,
                     "test_accuracy": wm.get("test_accuracy"), "test_top5": wm.get("test_top5"),
                     "train_videos": wm.get("train_videos"), "source": str(wm.get("source") or "").replace("ASL Citizen", "Citizen dataset"),
                     "full": wm.get("kind") == "mlp", "tta": WORD_TTA,
                     "min_share": WORD_MIN_SHARE, "reliable": wm.get("reliable"),
                     "confused": wm.get("confused")}
        print(f"Word model: {len(WORD_INFO['signs'])} signs ({WORD_MODEL_PATH.name})")
    except Exception as error:  # noqa: BLE001
        WORD_INFO["error"] = f"Could not load {WORD_MODEL_PATH.name}: {error}"
else:
    WORD_INFO["error"] = ("No word-sign model yet. Double-click train_word_model.bat "
                          "(20 signs), or extract_word_features.bat then train_full_word_model.bat (all signs).")


def letter_features(landmarks, aspect: float) -> np.ndarray:
    """Same 63 features as the training script. x and z are rescaled by the frame's
    width/height because the Kaggle photos are square and the webcam is not."""
    pts = np.array([[p.x, p.y, p.z] for p in landmarks.landmark])
    pts[:, 0] *= aspect
    pts[:, 2] *= aspect
    pts[:, :2] -= pts[0, :2]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    pts[:, :2] = pts[:, :2] / scale if scale > 1e-6 else 0
    return pts.flatten().reshape(1, -1)


class LetterSession:
    """11-frame voting, 80% agreement, lock released after 5 frames with no hand."""

    def __init__(self) -> None:
        self.hands = mp.solutions.hands.Hands(max_num_hands=1,
                                              min_detection_confidence=MIN_DETECTION_CONFIDENCE,
                                              min_tracking_confidence=MIN_TRACKING_CONFIDENCE)
        self.reset()

    def reset(self) -> None:
        self.buffer: deque[str] = deque(maxlen=BUFFER_SIZE)
        self.last_accepted = None
        self.missing = 0

    def process(self, frame_bgr, rgb) -> dict:
        result = self.hands.process(rgb)
        raw = accepted = stable = None
        agreement = 0.0
        if result.multi_hand_landmarks:
            self.missing = 0
            aspect = frame_bgr.shape[1] / frame_bgr.shape[0] if ASPECT else 1.0
            raw = str(LETTER_KNN.predict(letter_features(result.multi_hand_landmarks[0], aspect))[0]).strip().upper()
            self.buffer.append(raw)
        else:
            self.missing += 1
            self.buffer.clear()
            if self.missing >= RELEASE_FRAMES:
                self.last_accepted = None
        if self.buffer:
            stable, count = Counter(self.buffer).most_common(1)[0]
            agreement = count / BUFFER_SIZE
        if (len(self.buffer) == BUFFER_SIZE and stable and len(stable) == 1 and stable.isalpha()
                and agreement >= CONFIRM_THRESHOLD and stable != self.last_accepted):
            accepted = self.last_accepted = stable
            self.buffer.clear()
        return {"hand": bool(result.multi_hand_landmarks), "raw": raw, "leading": stable,
                "agreement": round(agreement, 3), "buffer": len(self.buffer), "accepted": accepted,
                "locked": self.last_accepted}


# ---------------- CAMERA ----------------
CAMERA_SOURCE = os.environ.get("CAMERA_SOURCE")  # optional test video
IDLE_STOP_SECONDS = 15


# ---------------- YOUR OWN WORD RECORDINGS ("Teach my version") ----------------
# Each recording is the frame list of one sign made by you. They are saved in
# data\my_word_samples.json and added (with augmentation, weighted x3) to the
# training samples stored in the model file, and the same classifier is refitted.
MY_WORDS_PATH = DATA_DIR / "my_word_samples.json"
WORD_LOCK = threading.Lock()


def _load_my_words() -> dict:
    try:
        return json.loads(MY_WORDS_PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


MY_WORDS: dict[str, list] = _load_my_words()
TEACH = {"target": None, "status": "", "id": 0}


MY_MODEL_PATH = BASE_DIR / "models" / "word_sign_mine.joblib"


def _recordings_key() -> str:
    import hashlib
    h = hashlib.sha1(json.dumps(MY_WORDS, sort_keys=True).encode())
    h.update(str(WORD_MODEL_PATH.stat().st_mtime).encode())
    return h.hexdigest()


def refit_word_model() -> None:
    global WORD_MODEL
    if not WORD_BASE or "X" not in WORD_BASE:
        return
    if not MY_WORDS:   # no recordings left: back to the trained model
        with WORD_LOCK:
            WORD_MODEL = WORD_BASE["model"]
        return
    from sklearn.base import clone
    key = _recordings_key()
    try:   # same recordings as last time: reuse the saved model, no training needed
        saved = joblib.load(MY_MODEL_PATH)
        if saved.get("key") == key:
            with WORD_LOCK:
                WORD_MODEL = single_thread(saved["model"])
            return
    except Exception:  # noqa: BLE001
        pass
    rng = np.random.default_rng(1)
    X, y = [WORD_BASE["X"]], [WORD_BASE["y"]]
    for sign, recs in MY_WORDS.items():
        for frames in recs:
            for _ in range(3):
                vecs = [WS.sequence_vector(g) for g in WS.augment(np.asarray(frames), rng, 6)]
                X.append(np.asarray(vecs, dtype=np.float32))
                y.append(np.array([sign] * len(vecs)))
    X, y = np.vstack(X), np.concatenate(y)
    base = clone(WORD_BASE["model"])
    try:   # separate process: the camera and video are not slowed down
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=1) as pool:
            model = pool.submit(fit_model, base, X, y).result()
    except Exception as error:  # noqa: BLE001
        print("Refit in a separate process failed, refitting here:", error)
        model = fit_model(base, X, y)
    try:
        joblib.dump({"key": key, "model": model}, MY_MODEL_PATH)
    except OSError:
        pass
    with WORD_LOCK:
        WORD_MODEL = model


def _refit_in_background(message: str) -> None:
    def job():
        TEACH["status"] = "Updating the model with your recordings..."
        try:
            refit_word_model()
            TEACH["status"] = message
        except Exception as error:  # noqa: BLE001
            TEACH["status"] = f"Could not update the model: {error}"
        TEACH["id"] += 1
    threading.Thread(target=job, daemon=True).start()


if MY_WORDS and WORD_MODEL is not None and WORD_INFO.get("teachable"):
    print(f"Your word recordings: {sum(len(v) for v in MY_WORDS.values())} for {', '.join(sorted(MY_WORDS))}")
    _refit_in_background("Model includes your recordings.")


def _word_reader():
    return WS.FrameReader(MIN_DETECTION_CONFIDENCE, MIN_TRACKING_CONFIDENCE, pose_every=1)   # every frame, exactly like training


PROCESS_WIDTH = 640   # frames are shrunk to this width for MediaPipe (faster, same features)


def _classify_async(cam, frames) -> None:
    """Run the classifier off the camera thread so the video never stalls."""
    def job():
        with WORD_LOCK:
            model = WORD_MODEL
        top = WS.top_matches_frames(model, frames, 5, WORD_LABELS, WORD_TTA)
        cam._event({"kind": "word", "top": top, "unsure": bool(top and top[0]["share"] < WORD_MIN_SHARE)})
    threading.Thread(target=job, daemon=True).start()


class Camera:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.running = False
        self.mode = "letters"
        self.reset_requested = False
        self.last_poll = 0.0
        self.jpeg = None
        self.frame_id = 0
        self.frame_size = None
        self.fps = 0.0
        self.status = "Camera off"
        self.error = None
        self.result: dict = {}
        self.events: deque = deque(maxlen=50)
        self.event_id = 0

    def touch(self) -> None:
        self.last_poll = time.time()
        with self.lock:
            if not self.running:
                self.running, self.status, self.error = True, "Starting camera...", None
                threading.Thread(target=self.run, daemon=True).start()

    def open(self):
        if CAMERA_SOURCE:
            cap = cv2.VideoCapture(int(CAMERA_SOURCE) if CAMERA_SOURCE.isdigit() else CAMERA_SOURCE)
            return cap if cap.isOpened() else None
        backends = (cv2.CAP_DSHOW, cv2.CAP_MSMF) if os.name == "nt" else (cv2.CAP_ANY,)
        for index in (0, 1):
            for backend in backends:
                cap = cv2.VideoCapture(index, backend)
                if cap.isOpened():
                    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)          # always the newest frame (less delay)
                    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        return cap
                cap.release()
        return None

    def _event(self, data: dict) -> None:
        with self.lock:
            self.event_id += 1
            self.events.append({"id": self.event_id, **data})

    def run(self) -> None:
        cap = letters = words = None
        try:
            cap = self.open()
            if cap is None:
                raise RuntimeError("Cannot open the webcam. Close other apps that use the camera "
                                   "(including FingerFlow) and try again.")
            self.status = "Camera on"
            frames, t0 = 0, time.time()
            # A separate thread reads the camera and updates the video picture at full
            # speed; this loop analyses the newest frame whenever it is free. So the
            # video stays smooth even when recognition is slower.
            latest = {"frame": None, "id": 0, "error": None}
            alive = {"on": True}

            def grab():
                video_file = CAMERA_SOURCE and not CAMERA_SOURCE.isdigit()
                while alive["on"]:
                    ok, f = cap.read()
                    if not ok:
                        if video_file:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            continue
                        latest["error"] = "Camera frame capture failed."
                        return
                    okj, jpg = cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    with self.lock:
                        if okj:
                            self.jpeg, self.frame_id = jpg.tobytes(), self.frame_id + 1
                        self.frame_size = [f.shape[1], f.shape[0]]
                        latest["frame"], latest["id"] = f, latest["id"] + 1
                    if video_file:
                        time.sleep(1 / 30)

            grabber = threading.Thread(target=grab, daemon=True)
            grabber.start()
            done_id = 0
            while time.time() - self.last_poll < IDLE_STOP_SECONDS:
                if latest["error"]:
                    raise RuntimeError(latest["error"])
                with self.lock:
                    frame, fid = latest["frame"], latest["id"]
                if frame is None or fid == done_id:
                    time.sleep(0.005)
                    continue
                done_id = fid
                time.sleep(0)   # let the video thread run
                if frame.shape[1] > PROCESS_WIDTH:
                    small = cv2.resize(frame, (PROCESS_WIDTH, int(frame.shape[0] * PROCESS_WIDTH / frame.shape[1])))
                else:
                    small = frame
                rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                reset, self.reset_requested = self.reset_requested, False
                if self.mode == "words" and WORD_MODEL is not None:
                    if words is None:
                        words = WS.WordSession(_word_reader)
                    if reset:
                        words.reset()
                    state, finished = words.process(rgb)
                    result = {"hand": state["hands"] > 0, "word_state": state}
                    if finished:
                        target = TEACH["target"]
                        if target:
                            TEACH["target"] = None
                            # Safety check: only keep a recording that the ORIGINAL model already
                            # places in its top 3 for this sign, so a wrong sign is not learned.
                            base_top = [t["sign"] for t in WS.top_matches_frames(WORD_BASE["model"], finished, 3, WORD_LABELS, WORD_TTA)]
                            if target not in base_top:
                                self._event({"kind": "rejected", "sign": target, "top": base_top})
                                TEACH["status"] = (f"Not saved: that did not look like {target} "
                                                   f"(closest: {', '.join(base_top)}). Watch the example and try again.")
                                continue
                            MY_WORDS.setdefault(target, []).append(np.asarray(finished).round(4).tolist())
                            MY_WORDS_PATH.write_text(json.dumps(MY_WORDS), encoding="utf-8")
                            self._event({"kind": "taught", "sign": target, "count": len(MY_WORDS[target])})
                            _refit_in_background(f"Saved your version of {target} "
                                                 f"({len(MY_WORDS[target])} recording(s)). Model updated.")
                        else:
                            _classify_async(self, finished)
                elif self.mode == "letters" and LETTER_KNN is not None:
                    if letters is None:
                        letters = LetterSession()
                    if reset:
                        letters.reset()
                    result = letters.process(small, rgb)
                    if result["accepted"]:
                        self._event({"kind": "letter", "letter": result["accepted"]})
                else:
                    result = {"hand": False}
                frames += 1
                if time.time() - t0 >= 1:
                    self.fps, frames, t0 = frames / (time.time() - t0), 0, time.time()
                with self.lock:
                    self.result = result
            alive["on"] = False
            grabber.join(timeout=2)
            self.status = "Camera off (no page open)"
        except Exception as error:  # noqa: BLE001
            self.error, self.status = str(error), "Camera stopped"
            print("CAMERA ERROR:", error)
        finally:
            if "alive" in locals():
                alive["on"] = False
                grabber.join(timeout=2)
            if cap is not None:
                cap.release()
            for s in (letters, words):
                if s is not None:
                    (s.close() if hasattr(s, "close") else s.hands.close())
            with self.lock:
                self.running, self.result, self.jpeg = False, {}, None


CAMERA = Camera()

# ---------------- EXAMPLE PICTURES (letters) ----------------


def _read(name: str) -> str:
    try:
        return (DATA_DIR / name).read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _letter_root(folder: Path, depth: int = 4) -> Path | None:
    """The folder that has A, B, C... subfolders (the Kaggle train folder is nested)."""
    if not folder.is_dir():
        return None
    subs = {p.name.upper() for p in folder.iterdir() if p.is_dir()}
    if sum(1 for l in LETTERS if l in subs) >= 20:
        return folder
    if depth:
        for p in sorted(folder.iterdir()):
            if p.is_dir() and "test" not in p.name.lower():
                found = _letter_root(p, depth - 1)
                if found:
                    return found
    return None


LETTER_IMAGES: dict[str, Path] = {}
_root = _letter_root(Path(_read("letters_folder.txt"))) if _read("letters_folder.txt") else None
if _root:
    for sub in _root.iterdir():
        if sub.is_dir() and len(sub.name) == 1 and sub.name.isalpha():
            imgs = sorted((p for p in sub.iterdir() if p.suffix.lower() in IMAGE_EXT),
                          key=lambda p: (len(p.name), p.name))
            if imgs:
                LETTER_IMAGES[sub.name.upper()] = imgs[min(len(imgs) - 1, 10)]
print(f"Example pictures for: {''.join(sorted(LETTER_IMAGES)) or 'no letters'}")

# ---------------- API ----------------
app = FastAPI(title="SignPath")


# ---------------- SPELL A WORD: autocorrect + link to word signs ----------------
# The finished fingerspelled word is checked against the word signs the app knows and
# the 20,000 most common English words (most frequent first). A word is corrected only
# when a candidate is at least 75% similar (difflib), the same rule as FingerFlow.
import difflib  # noqa: E402
import re  # noqa: E402

try:
    COMMON = [w.strip().lower() for w in open(Path(__file__).with_name("common_words.txt"), encoding="utf-8") if w.strip().isalpha()]
except OSError:
    COMMON = []


def _norm(w: str) -> str:
    return re.sub(r"[^A-Z]", "", str(w).upper())


def _close(word: str, pool: list[str], n: int, cutoff: float) -> list[str]:
    pool = [c for c in pool if abs(len(c) - len(word)) <= 2]
    return difflib.get_close_matches(word, pool, n=n, cutoff=cutoff)


@app.get("/api/spell")
def spell(word: str = ""):
    w = _norm(word)
    signs = {_norm(s): s for s in WORD_INFO.get("signs", [])}
    common = [c.upper() for c in COMMON]
    if len(w) < 2:
        return {"word": w, "correction": None, "known": False, "suggestions": [], "sign": signs.get(w)}
    known = w in signs or w in set(common)
    correction = None
    if not known:
        best = _close(w, list(signs), 1, 0.75) or _close(w, common, 1, 0.75)
        correction = best[0] if best else None
    suggestions = []
    for c in _close(w, list(signs), 3, 0.6) + _close(w, common, 5, 0.6):
        if c not in suggestions and c != w:
            suggestions.append(c)
    final = correction or w
    return {"word": w, "correction": correction, "known": known, "suggestions": suggestions[:5],
            "sign": signs.get(final)}


@app.get("/api/health")
def health():
    return {"letters": LETTER_INFO, "words": WORD_INFO,
            "letter_images": sorted(LETTER_IMAGES), "word_videos": sorted(WORD_EXAMPLES)}


@app.get("/api/letter_image/{letter}")
def letter_image(letter: str):
    path = LETTER_IMAGES.get(letter.upper())
    if not path or not path.exists():
        raise HTTPException(404, "No picture for this letter.")
    return FileResponse(path)


@app.get("/api/word_video/{sign}")
def word_video(sign: str):
    path = WORD_EXAMPLES.get(sign.upper())
    if not path or not os.path.exists(path):
        raise HTTPException(404, "No example video for this sign.")
    return FileResponse(path, media_type="video/mp4")


@app.post("/api/words/teach")
def words_teach(body: dict):
    sign = str(body.get("sign", "")).upper()
    if not WORD_INFO.get("teachable"):
        raise HTTPException(400, "Teaching needs a model made by train_word_model.bat.")
    if sign not in WORD_INFO["signs"]:
        raise HTTPException(400, "Unknown sign.")
    TEACH["target"] = sign if not body.get("cancel") else None
    TEACH["status"] = f"Recording your version of {sign}: raise your hands, sign, lower them." if TEACH["target"] else ""
    CAMERA.reset_requested = True
    return {"ok": True}


@app.post("/api/words/clear")
def words_clear(body: dict):
    sign = str(body.get("sign", "")).upper()
    MY_WORDS.pop(sign, None)
    MY_WORDS_PATH.write_text(json.dumps(MY_WORDS), encoding="utf-8")
    _refit_in_background(f"Removed your recordings of {sign}.")
    return {"ok": True}


@app.get("/api/words/mine")
def words_mine():
    return {"counts": {k: len(v) for k, v in MY_WORDS.items()}, "teach": TEACH}


@app.post("/api/reset")
def reset():
    CAMERA.touch()
    CAMERA.reset_requested = True
    return {"last_event": CAMERA.event_id}


@app.get("/api/state")
def state(after: int = 0, mode: str = "letters"):
    CAMERA.mode = "words" if mode == "words" else "letters"
    CAMERA.touch()
    with CAMERA.lock:
        return {"running": CAMERA.running, "status": CAMERA.status, "error": CAMERA.error,
                "frame_size": CAMERA.frame_size, "fps": round(CAMERA.fps, 1),
                "result": CAMERA.result, "last_event": CAMERA.event_id, "teach": TEACH,
                "events": [e for e in CAMERA.events if e["id"] > after]}


@app.get("/api/stream")
def stream():
    CAMERA.touch()

    def frames():
        last, idle = -1, time.time()
        while time.time() - idle < 5:
            with CAMERA.lock:
                jpeg, fid = CAMERA.jpeg, CAMERA.frame_id
            if jpeg is not None and fid != last:
                last, idle = fid, time.time()
                yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
            else:
                time.sleep(0.02)

    return StreamingResponse(frames(), media_type="multipart/x-mixed-replace; boundary=frame")


@app.middleware("http")
async def no_cache(request, call_next):
    response = await call_next(request)
    if not request.url.path.startswith(("/api/stream", "/api/word_video")):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/", StaticFiles(directory=WEB_DIR, html=True), name="web")

if os.environ.get("OPEN_BROWSER") == "1":
    import socket
    import webbrowser

    def _open_when_ready() -> None:
        for _ in range(300):
            try:
                with socket.create_connection(("127.0.0.1", 8001), timeout=1):
                    webbrowser.open("http://127.0.0.1:8001")
                    return
            except OSError:
                time.sleep(0.5)

    os.environ["OPEN_BROWSER"] = "0"
    threading.Thread(target=_open_when_ready, daemon=True).start()
