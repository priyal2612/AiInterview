// Consent-based proctoring signals, measured in this browser (a port of AICoach's use-proctoring, use-camera-proctoring
// and vision hooks). No image or video leaves the browser for this: only {kind, at, duration_ms} events, which the
// server turns into flags for a person to review - never a verdict, never a score change.
//
//   page      tab_hidden / window_blur (one "away" period with its duration), fullscreen_exit, paste, copy
//   tracks    camera_off, mic_muted (periods)
//   camera    no_face_visible, multiple_faces, looking_away (head turned/tilted vs the candidate's own baseline, or
//             eyes off-screen) - MediaPipe FaceLandmarker, checked every second;
//             phone_visible, book_visible, another_person - MediaPipe ObjectDetector (EfficientDet-Lite2), every 3 s
//             Without MediaPipe, the browser's FaceDetector counts faces; with neither, camera checks are "unavailable".
// Something seen for 1 s or more counts, and the candidate sees a short warning while it lasts.

const VERSION = "1.2.3";
const CDN = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${VERSION}`;
const MODELS = "https://storage.googleapis.com/mediapipe-models";
const FACE_MODEL = `${MODELS}/face_landmarker/face_landmarker/float16/1/face_landmarker.task`;
const OBJECT_MODEL = `${MODELS}/object_detector/efficientdet_lite2/int8/1/efficientdet_lite2.tflite`;
const OBJECT_SCORE = { "cell phone": 0.4, book: 0.5, person: 0.6 };
const BATCH_MS = 5000, MAX_BATCH = 100, CHECK_MS = 1000, OBJECT_EVERY = 3, MAX_FAILURES = 5;
const MAX_YAW = 30, MAX_PITCH = 22, BASELINE_FRAMES = 8, MIN_MS = 1000;

export const ALERTS = {
  no_face_visible: "We can't see your face - please stay in front of the camera.",
  multiple_faces: "More than one face is in view.",
  looking_away: "Please look at the screen.",
  phone_visible: "A phone is in view - please put it away.",
  book_visible: "A book or notes are in view.",
  another_person: "Someone else seems to be in the room.",
};

function period(report, kind, minMs = 0) {
  let since = 0;
  return {
    open() { if (!since) since = Date.now(); },
    close() { if (!since) return; const ms = Date.now() - since; since = 0; if (ms >= minMs) report(kind, ms); },
    get due() { return since > 0 && Date.now() - since >= minMs; },
  };
}

const median = (xs) => [...xs].sort((a, b) => a - b)[Math.floor(xs.length / 2)];

function gazeJudge() {
  const yaws = [], pitches = [];
  return (f) => {
    if (f.faces !== 1 || f.yaw === null || f.pitch === null) return false;
    if (yaws.length < BASELINE_FRAMES) {
      if (!f.eyesAway && Math.abs(f.yaw) < MAX_YAW && Math.abs(f.pitch) < MAX_PITCH) { yaws.push(f.yaw); pitches.push(f.pitch); }
      return f.eyesAway || Math.abs(f.yaw) > MAX_YAW + 5 || Math.abs(f.pitch) > MAX_PITCH + 5;
    }
    return f.eyesAway || Math.abs(f.yaw - median(yaws)) > MAX_YAW || Math.abs(f.pitch - median(pitches)) > MAX_PITCH;
  };
}

function headAngles(m) {
  const r = (row, col) => m[col * 4 + row];
  const deg = 180 / Math.PI;
  return { yaw: Math.atan2(r(0, 2), r(2, 2)) * deg, pitch: Math.asin(Math.max(-1, Math.min(1, -r(1, 2)))) * deg };
}

function eyesAway(s) {
  const v = (k) => s[k] ?? 0;
  if ((v("eyeBlinkLeft") + v("eyeBlinkRight")) / 2 > 0.5) return false;
  const left = (v("eyeLookOutLeft") + v("eyeLookInRight")) / 2;
  const right = (v("eyeLookInLeft") + v("eyeLookOutRight")) / 2;
  const down = (v("eyeLookDownLeft") + v("eyeLookDownRight")) / 2;
  return left > 0.6 || right > 0.6 || down > 0.6;
}

async function loadVision(prefer = "GPU") {
  let landmarker = null, detector = null, delegate = prefer;
  try {
    const vision = await import(`${CDN}/vision_bundle.mjs`);
    const files = await vision.FilesetResolver.forVisionTasks(`${CDN}/wasm`);
    const faceOpts = (d) => ({ baseOptions: { modelAssetPath: FACE_MODEL, delegate: d }, runningMode: "VIDEO",
      numFaces: 3, outputFaceBlendshapes: true, outputFacialTransformationMatrixes: true });
    try { landmarker = await vision.FaceLandmarker.createFromOptions(files, faceOpts(prefer)); }
    catch (e) { if (prefer === "CPU") throw e; delegate = "CPU"; landmarker = await vision.FaceLandmarker.createFromOptions(files, faceOpts("CPU")); }
    try { // always on the CPU: the int8 model's GPU output is noise (AICoach objects.ts)
      detector = await vision.ObjectDetector.createFromOptions(files, {
        baseOptions: { modelAssetPath: OBJECT_MODEL, delegate: "CPU" }, runningMode: "VIDEO", maxResults: 8,
        scoreThreshold: Math.min(...Object.values(OBJECT_SCORE)), categoryAllowlist: Object.keys(OBJECT_SCORE) });
    } catch (e) { console.warn("[proctoring] object checks unavailable", e); }
  } catch (e) {
    console.warn("[proctoring] MediaPipe unavailable", e);
    landmarker?.close();
    return null;
  }
  return {
    delegate,
    faces(video, at) {
      const res = landmarker.detectForVideo(video, at);
      const faces = res.faceLandmarks.length;
      const m = res.facialTransformationMatrixes?.[0]?.data;
      const a = m && m.length >= 16 ? headAngles(m) : null;
      const shapes = {};
      for (const c of res.faceBlendshapes?.[0]?.categories ?? []) shapes[c.categoryName] = c.score;
      return { faces, yaw: a?.yaw ?? null, pitch: a?.pitch ?? null, eyesAway: faces > 0 && eyesAway(shapes) };
    },
    objects: detector ? (video, at) => {
      const found = { phones: 0, books: 0, people: 0 };
      for (const d of detector.detectForVideo(video, at).detections) {
        const top = d.categories[0];
        if (!top || !(top.categoryName in OBJECT_SCORE) || top.score < OBJECT_SCORE[top.categoryName]) continue;
        if (top.categoryName === "cell phone") found.phones++; else if (top.categoryName === "book") found.books++; else found.people++;
      }
      return found;
    } : null,
    close() { landmarker.close(); detector?.close(); },
  };
}

async function nativeFaceCounter() {
  if (!("FaceDetector" in globalThis)) return null;
  try {
    const d = new globalThis.FaceDetector({ fastMode: true, maxDetectedFaces: 3 });
    return async (video) => (await d.detect(video)).length;
  } catch (_) { return null; }
}

/** Starts every check. Returns {stop()}; `onAlerts(list)` and `onStatus("on"|"basic"|"unavailable")` update the page. */
export function startProctoring({ api, stream, video, onAlerts = () => {}, onStatus = () => {} }) {
  const queue = [];
  const report = (kind, duration_ms = 0) =>
    queue.push({ kind, at: new Date().toISOString(), duration_ms: Math.max(0, Math.round(duration_ms)) });
  const flush = (keepalive = false) => {
    while (queue.length) {
      const batch = queue.splice(0, MAX_BATCH);
      fetch(`${api}/proctoring`, { method: "POST", keepalive, headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ events: batch }) })
        .then((r) => { if (!r.ok && r.status >= 500 && !keepalive) queue.unshift(...batch); })
        .catch(() => { if (!keepalive) queue.unshift(...batch); });
    }
  };

  // ---- the page: away periods, fullscreen, clipboard
  let awayAt = 0, wasHidden = false;
  const leave = () => { if (!awayAt) awayAt = Date.now(); if (document.hidden) wasHidden = true; };
  const closeAway = () => {
    if (!awayAt) return false;
    report(wasHidden ? "tab_hidden" : "window_blur", Date.now() - awayAt);
    awayAt = 0; wasHidden = false;
    return true;
  };
  const back = () => { if (!document.hidden && document.hasFocus() && closeAway()) flush(); };
  const onVisibility = () => (document.hidden ? leave() : back());
  const onFullscreen = () => { if (!document.fullscreenElement) report("fullscreen_exit"); };
  const onPaste = () => report("paste");
  const onCopy = () => report("copy");
  const onPageHide = () => { closeAway(); flush(true); };
  if (document.hidden || !document.hasFocus()) leave();
  document.addEventListener("visibilitychange", onVisibility);
  window.addEventListener("blur", leave);
  window.addEventListener("focus", back);
  document.addEventListener("fullscreenchange", onFullscreen);
  document.addEventListener("paste", onPaste);
  document.addEventListener("copy", onCopy);
  window.addEventListener("pagehide", onPageHide);
  const batchTimer = setInterval(() => flush(), BATCH_MS);

  // ---- camera and microphone tracks
  const cameraOff = period(report, "camera_off"), micMuted = period(report, "mic_muted");
  const cam = stream.getVideoTracks()[0], mic = stream.getAudioTracks()[0];
  let cameraOn = false;
  const camState = () => { cameraOn = !!cam && cam.readyState === "live" && !cam.muted && cam.enabled; cameraOn ? cameraOff.close() : cameraOff.open(); };
  const micState = () => { const on = !!mic && mic.readyState === "live" && !mic.muted && mic.enabled; on ? micMuted.close() : micMuted.open(); };
  camState(); micState();
  const trackEvents = ["mute", "unmute", "ended"];
  trackEvents.forEach((ev) => { cam?.addEventListener(ev, camState); mic?.addEventListener(ev, micState); });

  // ---- what is in frame
  const watched = Object.fromEntries(Object.keys(ALERTS).map((k) => [k, period(report, k, MIN_MS)]));
  const set = (k, on) => (on ? watched[k].open() : watched[k].close());
  const closeAll = () => Object.values(watched).forEach((p) => p.close());
  const lookingAway = gazeJudge();
  let stopped = false, timer = 0, shown = "", vision = null, native = null, tick = 0, lastAt = 0, failures = 0;
  const showAlerts = () => {
    const now = Object.keys(watched).filter((k) => watched[k].due).map((k) => ALERTS[k]);
    const key = now.join("|");
    if (key !== shown) { shown = key; onAlerts(now); }
  };
  const check = async () => {
    if (stopped) return;
    if (video.readyState >= 2 && cameraOn) {
      try {
        const at = Math.max(performance.now(), lastAt + 1);
        lastAt = at;
        const faces = vision ? vision.faces(video, at) : { faces: await native(video), yaw: null, pitch: null, eyesAway: false };
        set("no_face_visible", faces.faces === 0);
        set("multiple_faces", faces.faces >= 2);
        set("looking_away", lookingAway(faces));
        if (vision?.objects && tick++ % OBJECT_EVERY === 0) {
          const o = vision.objects(video, at + 0.5);
          set("phone_visible", o.phones > 0);
          set("book_visible", o.books > 0);
          set("another_person", o.people >= 2);
        }
        failures = 0;
      } catch (e) {
        if (++failures === 1) console.warn("[proctoring] a camera check failed", e);
        if (failures >= MAX_FAILURES) {
          failures = 0;
          if (vision?.delegate === "GPU") { vision.close(); vision = await loadVision("CPU"); }
          else { closeAll(); onStatus("unavailable"); return; }
          if (!vision) { closeAll(); onStatus("unavailable"); return; }
        }
      }
    } else {
      closeAll(); // camera off is reported as camera_off, not as "no face"
    }
    showAlerts();
    if (!stopped) timer = setTimeout(check, CHECK_MS);
  };
  (async () => {
    if (!cam) { onStatus("unavailable"); return; }
    vision = await loadVision();
    if (!vision) native = await nativeFaceCounter();
    if (stopped) { vision?.close(); return; }
    if (!vision && !native) { onStatus("unavailable"); return; }
    onStatus(vision ? "on" : "basic");
    check();
  })();

  return {
    report,
    stop() {
      if (stopped) return;
      stopped = true;
      clearTimeout(timer);
      clearInterval(batchTimer);
      closeAll(); cameraOff.close(); micMuted.close(); closeAway();
      vision?.close();
      trackEvents.forEach((ev) => { cam?.removeEventListener(ev, camState); mic?.removeEventListener(ev, micState); });
      document.removeEventListener("visibilitychange", onVisibility);
      window.removeEventListener("blur", leave);
      window.removeEventListener("focus", back);
      document.removeEventListener("fullscreenchange", onFullscreen);
      document.removeEventListener("paste", onPaste);
      document.removeEventListener("copy", onCopy);
      window.removeEventListener("pagehide", onPageHide);
      onAlerts([]);
      flush(true); // the last batch: the server accepts it for a short while after the end
    },
  };
}
