"""Word-level sign recognition for SignPath (Microsoft Citizen dataset), version 2.

What changed from version 1, and why it helps:
  * Body-relative positions. MediaPipe Pose finds the shoulders; each wrist position is
    measured from the middle of the shoulders and divided by the shoulder width. So it
    no longer matters how far you sit from the camera or where you are in the picture
    (in v1 the raw picture position was used, which differs for every signer).
  * Pixel-space hand shape. Hand points are converted to pixels before scaling, so
    wide (16:9) dataset videos and a 4:3 webcam give the same hand shape.
  * Only the "active" part of a sign is used: frames where a hand is raised above
    the waist. Resting hands in the lap (common in Microsoft Citizen dataset videos, and when you
    sit in front of a webcam) no longer start or stretch a sign.
  * Movement is added: per-step wrist velocities.

Per frame, for 2 hand slots (MediaPipe "Right" / "Left"):
  63 hand-shape numbers + wrist x, y relative to the shoulders + present flag = 66
One sign = active frames resampled to SEQ_LEN steps (+ wrist velocities), flattened.
"""

from __future__ import annotations

import numpy as np

FEATURE_VERSION = 2
SEQ_LEN = 16
PER_HAND = 66
FRAME_DIM = 2 * PER_HAND

# A hand counts as "raised" when its wrist is above this many shoulder-widths
# below the shoulder line (about waist height).
ACTIVE_BELOW_SHOULDERS = 1.3

# Live segmentation: a sign starts when a hand is raised and ends after END_GAP_SECONDS
# with no raised hand (or after MAX_FRAMES). Time-based, so it does not depend on fps.
END_GAP_SECONDS = 0.45
MIN_FRAMES = 6
MAX_FRAMES = 150


class FrameReader:
    """MediaPipe Hands (2 hands) + Pose (lite) for one video or the webcam."""

    def __init__(self, det=0.3, track=0.5, pose_every=1) -> None:
        import mediapipe as mp
        self.pose_every = pose_every   # live: shoulders barely move, so check them less often
        self.count = 0
        self.hands = mp.solutions.hands.Hands(max_num_hands=2, min_detection_confidence=det,
                                              min_tracking_confidence=track)
        self.pose = mp.solutions.pose.Pose(model_complexity=0, min_detection_confidence=0.3,
                                           min_tracking_confidence=0.5)
        self.body = None   # last good (cx, cy, width) in pixels

    def close(self) -> None:
        self.hands.close()
        self.pose.close()

    def read(self, rgb):
        """Returns (frame vector or None, raised: bool, number of hands)."""
        h, w = rgb.shape[:2]
        self.count += 1
        pres = self.pose.process(rgb) if (self.body is None or self.count % self.pose_every == 0) else None
        if pres is not None and pres.pose_landmarks:
            lm = pres.pose_landmarks.landmark
            ls, rs = lm[11], lm[12]
            if min(ls.visibility, rs.visibility) > 0.3:
                cx, cy = (ls.x + rs.x) / 2 * w, (ls.y + rs.y) / 2 * h
                width = max(np.hypot((ls.x - rs.x) * w, (ls.y - rs.y) * h), 1.0)
                self.body = (cx, cy, width)
        body = self.body or (w / 2, h * 0.55, w * 0.3)   # guess if shoulders not seen
        hres = self.hands.process(rgb)
        vec, raised, n = frame_vector(hres, w, h, body)
        return vec, raised, n


def hand_vector(landmarks, w, h, body):
    cx, cy, width = body
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in landmarks.landmark], dtype=float)
    wrist = pts[0, :2].copy()
    pts -= pts[0]
    scale = np.max(np.linalg.norm(pts[:, :2], axis=1))
    if scale > 1e-6:
        pts /= scale
    pos = np.array([(wrist[0] - cx) / width, (wrist[1] - cy) / width])
    return np.concatenate([pts.flatten(), pos, [1.0]]), pos[1] < ACTIVE_BELOW_SHOULDERS


def frame_vector(result, w, h, body):
    if not result.multi_hand_landmarks:
        return None, False, 0
    out = np.zeros(FRAME_DIM)
    used, raised = set(), False
    for i, lm in enumerate(result.multi_hand_landmarks[:2]):
        label = "Right"
        if result.multi_handedness and i < len(result.multi_handedness):
            label = result.multi_handedness[i].classification[0].label
        slot = 0 if label == "Right" else 1
        if slot in used:
            slot = 1 - slot
        used.add(slot)
        vec, up = hand_vector(lm, w, h, body)
        out[slot * PER_HAND:(slot + 1) * PER_HAND] = vec
        raised = raised or up
    return out, raised, len(result.multi_hand_landmarks)


def active_frames(frames, raised):
    """Keep the stretch from the first to the last raised frame."""
    idx = [i for i, r in enumerate(raised) if r]
    if len(idx) >= 3:
        return frames[idx[0]:idx[-1] + 1]
    return frames


def sequence_vector(frames) -> np.ndarray:
    """Resample frame vectors to SEQ_LEN steps, add wrist velocities, flatten."""
    arr = np.asarray(frames, dtype=float)
    if len(arr) == 1:
        arr = np.repeat(arr, 2, axis=0)
    src = np.linspace(0, 1, len(arr))
    dst = np.linspace(0, 1, SEQ_LEN)
    res = np.empty((SEQ_LEN, arr.shape[1]))
    for d in range(arr.shape[1]):
        res[:, d] = np.interp(dst, src, arr[:, d])
    pos = res.reshape(SEQ_LEN, 2, PER_HAND)[:, :, 63:65]          # wrist x, y per hand
    vel = np.diff(pos, axis=0, prepend=pos[:1]).reshape(SEQ_LEN, 4) * 3.0
    return np.concatenate([res, vel], axis=1).flatten()


def mirror_frames(frames):
    """The same sign made with the other hand: swap hand slots and flip x."""
    arr = np.asarray(frames, dtype=float).reshape(len(frames), 2, PER_HAND).copy()
    arr = arr[:, ::-1, :]
    pts = arr[:, :, :63].reshape(len(frames), 2, 21, 3)
    pts[..., 0] *= -1
    arr[:, :, :63] = pts.reshape(len(frames), 2, 63)
    arr[:, :, 63] *= -1
    return arr.reshape(len(frames), FRAME_DIM)


def augment(frames, rng, n=6, mirror=True):
    """Extra training copies: small changes in timing, position, size and speed."""
    frames = np.asarray(frames, dtype=float)
    out = [frames]
    if mirror:
        out.append(mirror_frames(frames))
    for _ in range(n):
        f = frames if rng.random() < 0.7 or not mirror else mirror_frames(frames)
        L = len(f)
        a = int(rng.integers(0, max(1, L // 8) + 1))
        b = L - int(rng.integers(0, max(1, L // 8) + 1))
        f = f[a:b] if b - a >= 3 else f
        if len(f) >= 4:       # random speed change
            t = np.sort(rng.uniform(0, 1, len(f)))
            t = (t - t[0]) / max(t[-1] - t[0], 1e-6)
            g = np.empty_like(f)
            for d in range(f.shape[1]):
                g[:, d] = np.interp(np.linspace(0, 1, len(f)), t, f[:, d])
            f = 0.5 * f + 0.5 * g
        f = f.reshape(len(f), 2, PER_HAND).copy()
        present = f[:, :, 65:66] > 0.5
        shift = rng.normal(0, 0.08, 2)
        scale = rng.normal(1, 0.08)
        f[:, :, 63:65] = np.where(present, f[:, :, 63:65] * scale + shift, f[:, :, 63:65])
        f[:, :, :63] += np.where(present, rng.normal(0, 0.02, (len(f), 2, 63)), 0)
        out.append(f.reshape(len(f), FRAME_DIM))
    return out


def top_matches(model, vec: np.ndarray, n: int = 3, labels=None) -> list[dict]:
    """Best n signs with their share (probabilities, or KNN neighbour votes)."""
    x = vec.reshape(1, -1)
    if hasattr(model, "predict_proba"):
        try:
            proba = model.predict_proba(x)[0]
            classes = list(model.classes_)
            names = [labels[c] for c in classes] if labels is not None else classes
            order = np.argsort(-proba)[:n]
            return [{"sign": str(names[i]), "share": round(float(proba[i]), 3)} for i in order]
        except Exception:  # noqa: BLE001
            pass
    best = str(model.predict(x)[0])
    return [{"sign": best, "share": 1.0}]


def tta_variants(frames):
    """Several views of one sign for test-time averaging: as signed, mirrored (other
    hand) and with the first/last 10% trimmed (start/end of a sign is the least sure)."""
    f = np.asarray(frames, dtype=float)
    out = [f, mirror_frames(f)]
    k = len(f) // 10
    if k and len(f) - 2 * k >= 4:
        out.append(f[k:len(f) - k])
    return out


def proba_frames(model, frames, tta=True):
    """Class probabilities for one sign, averaged over the views when tta is on."""
    views = tta_variants(frames) if tta else [np.asarray(frames, dtype=float)]
    X = np.asarray([sequence_vector(v) for v in views])
    return model.predict_proba(X).mean(axis=0)


def top_matches_frames(model, frames, n=3, labels=None, tta=True) -> list[dict]:
    """Like top_matches, but from the frames, with test-time averaging."""
    if not hasattr(model, "predict_proba"):
        return top_matches(model, sequence_vector(frames), n, labels)
    try:
        proba = proba_frames(model, frames, tta)
    except Exception:  # noqa: BLE001
        return top_matches(model, sequence_vector(frames), n, labels)
    classes = list(model.classes_)
    names = [labels[c] for c in classes] if labels is not None else classes
    order = np.argsort(-proba)[:n]
    return [{"sign": str(names[i]), "share": round(float(proba[i]), 3)} for i in order]


class WordSession:
    """Collects frames while a hand is raised, then returns the whole sign."""

    def __init__(self, reader_factory) -> None:
        self.reader = reader_factory()
        self.reset()

    def close(self) -> None:
        self.reader.close()

    def reset(self) -> None:
        self.frames, self.gap, self.last_up = [], 0, 0.0

    def process(self, rgb):
        import time
        vec, raised, n = self.reader.read(rgb)
        finished = None
        now = time.time()
        if vec is not None and raised:
            self.frames.append(vec)
            self.last_up = now
            if len(self.frames) >= MAX_FRAMES:
                finished, self.frames = self.frames, []
        elif self.frames:
            if now - self.last_up >= END_GAP_SECONDS:
                if len(self.frames) >= MIN_FRAMES:
                    finished = self.frames
                self.frames = []
        state = {"hands": n, "raised": bool(raised), "capturing": bool(self.frames), "frames": len(self.frames)}
        return state, finished
