/* The visitor's webcam and MediaPipe hand tracking, all inside the browser.
   Nothing is uploaded: frames are read from the video element and thrown away. */
import { LetterSession, WordSession } from "./recognizer.js";

const MP = new URL("./vendor/mediapipe/", import.meta.url);
let trackers = null;

/* Same networks and thresholds as the local app's MediaPipe Hands / Pose. */
async function loadTrackers() {
  const { HandLandmarker, PoseLandmarker } = await import("./vendor/mediapipe/vision_bundle.mjs");
  const files = { wasmLoaderPath: new URL("vision_wasm_internal.js", MP).href, wasmBinaryPath: new URL("vision_wasm_internal.wasm", MP).href };
  const hands = (numHands) => HandLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: new URL("hand_landmarker.task", MP).href, delegate: "CPU" }, runningMode: "VIDEO",
    numHands, minHandDetectionConfidence: 0.3, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  const one = await hands(1), two = await hands(2);
  const pose = await PoseLandmarker.createFromOptions(files, {
    baseOptions: { modelAssetPath: new URL("pose_landmarker_lite.task", MP).href, delegate: "CPU" }, runningMode: "VIDEO",
    minPoseDetectionConfidence: 0.3, minPosePresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  return { one, two, pose };
}

function cameraError(e) {
  if (e.name === "NotAllowedError") return "Camera access is blocked. Allow the camera for this page in your browser, then press Try again.";
  if (e.name === "NotFoundError") return "No camera was found. Connect one, then press Try again.";
  if (e.name === "NotReadableError") return "Another app is using the camera. Close it, then press Try again.";
  return `The camera could not start (${e.message || e.name}).`;
}

export class Camera {
  constructor(video, models, onUpdate) {
    this.video = video; this.models = models; this.onUpdate = onUpdate;
    this.mode = "letters"; this.run = 0; this.stream = null; this.clock = 0;
    this.letters = models.letters.model && new LetterSession(models.letters.model);
    this.words = models.words.model && new WordSession();
  }
  get running() { return this.stream !== null; }
  reset() { if (this.letters) this.letters.reset(); if (this.words) this.words.reset(); }

  async start() {
    if (this.starting || this.running) return;
    const me = ++this.run;
    this.starting = true;
    let stream = null;
    try {
      if (!navigator.mediaDevices) throw new Error("this browser does not offer camera access here");
      this.onUpdate({ status: "Waiting for camera permission…" });
      stream = await navigator.mediaDevices.getUserMedia({ audio: false, video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: "user" } });
      if (me === this.run) {
        this.video.srcObject = stream;
        await this.video.play();
        this.onUpdate({ status: "Loading hand tracking… (the first visit takes a little longer)" });
        trackers ||= loadTrackers().catch((e) => { trackers = null; throw new Error(`hand tracking did not load: ${e.message || e}`); });
        this.trackers = await trackers;
      }
      if (me !== this.run) { stream.getTracks().forEach((t) => t.stop()); return; }
      this.stream = stream;
      stream.getVideoTracks()[0].addEventListener("ended", () => { if (this.stream === stream) { this.stop(); this.onUpdate({ error: "The camera was disconnected." }); } });
      this.reset();
      this.loop(me);
    } catch (e) {
      if (stream) stream.getTracks().forEach((t) => t.stop());
      if (me === this.run) this.onUpdate({ error: cameraError(e) });
    } finally {
      if (me === this.run) this.starting = false;
    }
  }
  stop() {
    this.run += 1; this.starting = false;
    if (this.stream) this.stream.getTracks().forEach((t) => t.stop());
    this.stream = null; this.video.srcObject = null;
  }

  loop(me) {
    let last = -1, frames = 0, t0 = performance.now(), fps = 0;
    const next = () => setTimeout(tick, 0);
    const tick = () => {
      if (me !== this.run) return;
      if (this.video.currentTime === last || this.video.readyState < 2) { requestAnimationFrame(tick); return; }
      last = this.video.currentTime;
      try {
        const update = this.analyse();
        frames += 1;
        const now = performance.now();
        if (now - t0 >= 1000) { fps = frames * 1000 / (now - t0); frames = 0; t0 = now; }
        this.onUpdate({ running: true, fps, ...update });
      } catch (e) {
        this.stop(); this.onUpdate({ error: `Hand tracking stopped (${e.message || e}).` });
        return;
      }
      next();
    };
    tick();
  }

  analyse() {
    const v = this.video, w = v.videoWidth, h = v.videoHeight, words = this.mode === "words";
    this.clock = Math.max(this.clock + 1, performance.now());
    const found = (words ? this.trackers.two : this.trackers.one).detectForVideo(v, this.clock);
    // This MediaPipe version names the hands the other way round from the one used in training.
    const hands = found.landmarks.map((landmarks, i) => ({ landmarks, label: found.handedness[i][0].categoryName === "Right" ? "Left" : "Right" }));
    if (words && this.words) {
      const pose = this.trackers.pose.detectForVideo(v, this.clock).landmarks[0];
      const { state, finished } = this.words.process(hands, pose && [pose[11], pose[12]], w, h, performance.now());
      const event = finished && this.wordEvent(finished);
      return { result: { hand: hands.length > 0, word_state: state }, event };
    }
    if (!words && this.letters) {
      const result = this.letters.process(hands, w / h);
      return { result, event: result.accepted && { kind: "letter", letter: result.accepted } };
    }
    return { result: { hand: hands.length > 0 } };
  }
  wordEvent(frames) {
    const top = this.models.words.model.top(frames, 5);
    return { kind: "word", top, unsure: top[0].share < this.models.words.model.info.min_share };
  }
}
