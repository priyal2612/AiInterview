// The candidate's interview page. The live call is AICoach/sarvam_interview's page (mic -> 16 kHz PCM over the
// WebSocket, the interviewer's 16 kHz voice back), plus consent, proctoring (proctoring.js), the recording
// (recorder.js), rejoining after a dropped connection, and the report when the host lets the candidate see it.
import { startProctoring } from "./proctoring.js";
import { startRecording } from "./recorder.js";

const $ = (id) => document.getElementById(id);
const path = location.pathname;
const cut = path.lastIndexOf("/i/");
const BASE = path.slice(0, cut);
const TOKEN = decodeURIComponent(path.slice(cut + 3).split("/")[0]);
const API = `${BASE}/i/${encodeURIComponent(TOKEN)}`;
const STATIC = `${BASE}/static`;

let info = null, ws = null, ctx = null, mic = null, stream = null, bargeIn = false;
let sources = [], nextTime = 0, playing = false, audioDone = false, playTurn = 0;
let youMsg = null, lastYou = null, themMsgs = {}, outBus = null, analyser = null, raf = 0;
let proctor = null, recorder = null, ended = false, clockTimer = 0, startedAt = 0, previewCtx = null;
let phonePoll = 0, callPhonePoll = 0;

const show = (id) => ["loading", "closed", "setup", "call", "done"].forEach((s) => ($(s).hidden = s !== id));
const escapeHtml = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const setStatus = (text, cls = "") => {
  $("status").textContent = text; $("status").className = "pill " + cls;
  $("them-tile").dataset.state = cls || "connecting"; // sets the heartbeat speed on the interviewer's tile
};
const showError = (id, msg) => { $(id).hidden = !msg; $(id).textContent = msg || ""; };
const send = (obj) => { if (ws && ws.readyState === 1) ws.send(JSON.stringify(obj)); };
const setMuted = (muted) => mic && mic.port.postMessage({ muted });
const caption = (who, html) => { $("caption-who").textContent = who; $("caption-text").innerHTML = html; };
const tile = (id, on) => $(id).classList.toggle("active", on);
const safeUrl = (u) => (/^https?:\/\//i.test(u || "") ? u : ""); // links from the host: web links only
const needsPhone = () => !!(info.second_camera && info.consents?.proctoring);

async function api(pathname, options = {}) {
  const r = await fetch(`${API}${pathname}`, options);
  const data = await r.json().catch(() => ({}));
  if (!r.ok) throw new Error(data.error?.message || `HTTP ${r.status}`);
  return data;
}

function backLink(id) {
  if (!safeUrl(info?.return_url)) return;
  const a = $(id); a.href = info.return_url; a.hidden = false;
}

// ---- before the interview ----------------------------------------------------------------------------------------
async function load() {
  try { info = await api("/info"); } catch (e) {
    $("closed-text").textContent = e.message; show("closed"); return;
  }
  $("title").textContent = `${info.role} · ${info.level}`;
  const terminal = { processing: "Your interview is complete and is being processed.",
    completed: "This interview is complete.", cancelled: "This interview was cancelled.",
    expired: "This interview link has expired.", failed: "This interview is complete.",
    in_progress: "This interview is already open in another window." };
  if (info.status === "completed" && info.candidate_sees_report) { show("done"); pollReport(); backLink("done-back"); return; }
  if (terminal[info.status] && !info.can_rejoin) {
    $("closed-text").textContent = terminal[info.status]; backLink("closed-back"); show("closed"); return;
  }
  $("s-role").textContent = `${info.role} (${info.level})`;
  $("s-questions").textContent = info.questions;
  $("s-minutes").textContent = info.max_minutes;
  $("resume-box").hidden = !info.allow_resume_upload || info.has_resume;
  $("consent-proctoring").hidden = !info.proctoring;
  $("consent-recording").hidden = !info.recording;
  $("consent-required").hidden = !(info.require_consent && (info.proctoring || info.recording));
  $("phone-consent").hidden = !info.second_camera;
  if (info.can_rejoin) { $("start").textContent = "Rejoin interview"; }
  if (info.guided && !info.can_rejoin) setupGuided(); else setupQuick();
  show("setup");
}

// A mock interview (and any rejoin): one screen, as before.
function setupQuick() {
  document.querySelectorAll(".guided-only").forEach((el) => (el.hidden = true));
  if (info.guided) $("consents").hidden = true; // a rejoin: agreed at the start
  goPanel("ready");
}

// A recruiter interview: welcome and terms -> camera and microphone -> network -> phone camera -> get ready.
function setupGuided() {
  $("steps").hidden = false;
  $("welcome-consents").appendChild($("consents"));
  $("devices-slot").appendChild($("devices-row"));
  $("ready-quick").hidden = true; $("ready-guided").hidden = false; $("ready-title").textContent = "Get ready";
  $("w-name").textContent = info.name || "there";
  $("w-thanks").textContent = `Thank you for applying for the ${info.role} role${info.company ? ` at ${info.company}` : ""}.`
    + " This interview is the next step.";
  $("w-questions").textContent = info.questions; $("w-minutes").textContent = info.max_minutes;
  $("w-recording").hidden = !info.recording; $("w-phone").hidden = !info.second_camera;
  const link = (url, text) => (safeUrl(url) ? `<a href="${escapeHtml(url)}" target="_blank" rel="noopener">${text}</a>` : text);
  $("terms-text").innerHTML = info.terms_url || info.privacy_url
    ? `I have read and agree to the ${link(info.terms_url, "Terms &amp; Conditions")} and the ${link(info.privacy_url, "Privacy Policy")}.`
    : "I have read the above and agree to take this interview on these terms.";
  if (info.consents?.at) { // a reload after agreeing: keep the answers
    $("c-proctoring").checked = !!info.consents.proctoring; $("c-recording").checked = !!info.consents.recording;
  }
  ["c-terms", "c-proctoring", "c-recording"].forEach((id) => $(id).addEventListener("change", updateAgree));
  goStep("welcome");
}

const plan = () => ["welcome", "devices", "network", ...(needsPhone() ? ["phone"] : []), "ready"];
const goPanel = (name) => document.querySelectorAll("#setup [data-panel]").forEach((el) => (el.hidden = el.dataset.panel !== name));
const currentStep = () => document.querySelector("#setup [data-panel]:not([hidden])")?.dataset.panel;

function goStep(name) {
  clearInterval(phonePoll);
  const steps = plan(), at = steps.indexOf(name);
  document.querySelectorAll("#steps li").forEach((li) => {
    const i = steps.indexOf(li.dataset.step);
    li.hidden = i < 0; li.className = i < 0 ? "" : i < at ? "done" : i === at ? "current" : "";
  });
  goPanel(name); window.scrollTo(0, 0);
  if (name === "devices" && !stream) checkDevices();
  if (name === "network") runNetwork();
  if (name === "phone") phoneStep();
}
const nextStep = () => { const s = plan(); goStep(s[s.indexOf(currentStep()) + 1]); };
const prevStep = () => { const s = plan(); goStep(s[Math.max(0, s.indexOf(currentStep()) - 1)]); };

function updateAgree() {
  const both = !info.require_consent || ((!info.proctoring || $("c-proctoring").checked) && (!info.recording || $("c-recording").checked));
  $("agree").disabled = !($("c-terms").checked && both);
}

async function agree() {
  showError("welcome-error", ""); $("agree").disabled = true;
  try {
    info.consents = await api("/consent", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ proctoring: info.proctoring && $("c-proctoring").checked,
        recording: info.recording && $("c-recording").checked, terms: true }) });
    nextStep();
  } catch (e) { showError("welcome-error", e.message); } finally { updateAgree(); }
}

// ---- the network check: response time, then 1 MB down and 512 KB up --------------------------------------------
const mbps = (x) => `${x >= 10 ? Math.round(x) : x.toFixed(1)} Mbps`;
const bust = () => `r=${Math.random().toString(36).slice(2)}`;
async function timed(fn) { const t = performance.now(); await fn(); return Math.max((performance.now() - t) / 1000, 0.001); }

async function runNetwork() {
  $("net-next").disabled = $("net-again").disabled = true;
  ["n-rtt", "n-down", "n-up"].forEach((id) => ($(id).textContent = "…"));
  const v = $("n-verdict"); v.className = "verdict"; v.textContent = "Testing your connection…";
  try {
    const rtts = [];
    for (let i = 0; i < 5; i++) rtts.push(await timed(() => fetch(`${API}/net?${bust()}`, { cache: "no-store" }).then((r) => r.arrayBuffer())));
    const rtt = rtts.sort((a, b) => a - b)[2] * 1000;
    $("n-rtt").textContent = `${Math.round(rtt)} ms`;
    const DOWN = 1 << 20, UP = 512 * 1024;
    const down = (DOWN * 8) / 1e6 / await timed(() => fetch(`${API}/net?bytes=${DOWN}&${bust()}`, { cache: "no-store" }).then((r) => r.arrayBuffer()));
    $("n-down").textContent = mbps(down);
    const body = new Uint8Array(UP);
    for (let i = 0; i < UP; i += 65536) crypto.getRandomValues(body.subarray(i, i + 65536));
    const up = (UP * 8) / 1e6 / await timed(() => fetch(`${API}/net`, { method: "POST", body, cache: "no-store",
      headers: { "Content-Type": "application/octet-stream" } }).then((r) => { if (!r.ok) throw new Error(); return r.json(); }));
    $("n-up").textContent = mbps(up);
    const grade = rtt > 1000 || down < 0.5 || up < 0.5 ? "poor" : rtt < 300 && down >= 2 && up >= 1.5 ? "good" : "weak";
    v.className = "verdict " + grade;
    v.textContent = { good: "Your connection is good for the interview.",
      weak: "Your connection should work, but the call may lag. Close other downloads and video calls, or move closer to your Wi-Fi router.",
      poor: "Your connection is too slow for a smooth interview. Try another network, then test again." }[grade];
    $("net-next").textContent = grade === "poor" ? "Continue anyway" : "Continue";
  } catch (_) {
    v.className = "verdict poor"; v.textContent = "Couldn't reach the interview. Check your internet connection and test again.";
    $("net-next").textContent = "Continue anyway";
  } finally { $("net-next").disabled = $("net-again").disabled = false; }
}

// ---- the phone camera: a QR code, then the phone's picture here until it shows the laptop and hands ---------------
async function phoneStep() {
  $("qr").src = `${API}/companion.svg`;
  try { $("phone-link").textContent = (await api("/companion")).url; } catch (e) { $("phone-status").textContent = e.message; }
  pollPhone(); phonePoll = setInterval(pollPhone, 2000);
}

async function pollPhone() {
  let d; try { d = await api("/companion"); } catch (_) { return; }
  const pic = d.camera && d.has_picture;
  $("phone-wait").hidden = pic; $("phone-pic").hidden = !pic;
  $("phone-wait").textContent = d.connected ? "Phone connected: turn on its camera." : "Waiting for your phone…";
  if (pic) { const next = new Image(); next.onload = () => { $("phone-pic").src = next.src; }; next.src = `${API}/companion.jpg?t=${Date.now()}`; }
  $("phone-status").textContent = d.camera
    ? "Your phone camera is on. Check that it shows your laptop screen, keyboard and both hands, then continue."
    : d.connected ? "Your phone is connected: tap Turn on camera on it." : "Scan the QR code with your phone to connect it.";
  $("phone-next").disabled = !d.camera;
}

function watchPhone() { // during the call: the page shows when the phone camera goes off
  $("phone-pill").hidden = false; $("phone-alert-qr").src = `${API}/companion.svg`;
  const check = async () => {
    let d; try { d = await api("/companion"); } catch (_) { return; }
    $("phone-pill").className = "pill " + (d.camera ? "on" : "off");
    $("phone-pill").textContent = d.camera ? "Phone camera on" : "Phone camera off";
    $("phone-alert").hidden = d.camera;
  };
  check(); callPhonePoll = setInterval(check, 4000);
}

async function uploadResume() {
  const file = $("resume").files[0];
  if (!file) return;
  $("resume-status").textContent = `Reading ${file.name}…`; $("start").disabled = true;
  const form = new FormData(); form.append("file", file);
  try {
    const d = await api("/resume", { method: "POST", body: form });
    $("resume-status").textContent = `✓ ${d.words} words${d.truncated ? " (the first part is used)" : ""}`;
  } catch (e) {
    $("resume-status").textContent = "Couldn't use it: " + e.message; $("resume").value = "";
  } finally { $("start").disabled = !stream; }
}

async function checkDevices() {
  showError("setup-error", "");
  try {
    stream = await navigator.mediaDevices.getUserMedia({
      audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 },
      video: { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" } });
  } catch (e) {
    $("device-status").textContent = "The camera and microphone are needed: " + e.message; return;
  }
  $("preview").srcObject = stream;
  $("device-status").textContent = "Camera and microphone are working. Say something to see the level move.";
  previewCtx = new AudioContext();
  const an = previewCtx.createAnalyser(); an.fftSize = 512;
  previewCtx.createMediaStreamSource(stream).connect(an);
  const data = new Uint8Array(an.fftSize);
  const loop = () => {
    if (!previewCtx) return;
    an.getByteTimeDomainData(data);
    let peak = 0; for (const v of data) peak = Math.max(peak, Math.abs(v - 128) / 128);
    $("preview-level").style.width = Math.min(100, peak * 140) + "%";
    requestAnimationFrame(loop);
  };
  loop();
  $("check").hidden = true; $("start").disabled = false; $("devices-next").disabled = false;
}

async function start() {
  showError("setup-error", "");
  $("start").disabled = true;
  const consent = { proctoring: info.proctoring && $("c-proctoring").checked, recording: info.recording && $("c-recording").checked };
  try {
    if (!info.guided && (info.proctoring || info.recording)) info.consents = await api("/consent", { // guided: at the welcome
      method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(consent) });
  } catch (e) {
    if (!info.can_rejoin) { showError("setup-error", e.message); $("start").disabled = false; return; }
  }
  if (info.guided && needsPhone() && !info.can_rejoin) {
    const phone = await api("/companion").catch(() => null);
    if (phone && !phone.camera) {
      showError("setup-error", "Your phone camera isn't on. Go back to the phone step and connect it again.");
      $("start").disabled = false; return;
    }
  }
  if (previewCtx) { previewCtx.close(); previewCtx = null; }
  bargeIn = $("barge_in").checked;
  if (info.consents?.proctoring && document.documentElement.requestFullscreen) {
    try { await document.documentElement.requestFullscreen(); } catch (_) { /* not allowed in this frame */ }
  }
  await joinCall();
}

// ---- the call --------------------------------------------------------------------------------------------------
async function joinCall() {
  show("call");
  const name = (info.voice || "").split("_")[0];
  const them = name ? name[0].toUpperCase() + name.slice(1) : "Interviewer";
  $("them-label").textContent = them + " (interviewer)"; $("avatar").textContent = them[0];
  $("you-label").textContent = info.name || "You";
  $("cam").srcObject = stream;
  ctx = new AudioContext();
  await ctx.resume();
  await ctx.audioWorklet.addModule(`${STATIC}/mic-worklet.js`);
  outBus = ctx.createGain();
  analyser = ctx.createAnalyser(); analyser.fftSize = 512;
  outBus.connect(analyser); analyser.connect(ctx.destination);
  animate();
  const src = ctx.createMediaStreamSource(new MediaStream(stream.getAudioTracks()));
  mic = new AudioWorkletNode(ctx, "mic-16k");
  const sink = ctx.createGain(); sink.gain.value = 0;
  src.connect(mic); mic.connect(sink); sink.connect(ctx.destination);
  mic.port.onmessage = (e) => {
    $("level-bar").style.width = Math.min(100, e.data.level * 140) + "%";
    if (ws && ws.readyState === 1) ws.send(e.data.pcm);
  };
  if (info.consents?.recording) { // camera + both voices
    const mix = ctx.createMediaStreamDestination();
    src.connect(mix); outBus.connect(mix);
    recorder = startRecording({ stream: new MediaStream([...stream.getVideoTracks(), ...mix.stream.getAudioTracks()]),
      api: API, onStatus: (s) => { $("rec").hidden = s !== "recording"; } });
  }
  if (info.consents?.proctoring) {
    proctor = startProctoring({ api: API, stream, video: $("cam"),
      onAlerts: (list) => { $("alerts").hidden = !list.length; $("alerts").textContent = list.join(" "); },
      onStatus: (s) => { $("proctor-status").textContent = { on: "Proctoring on", basic: "Proctoring on (basic)",
        unavailable: "Camera checks unavailable" }[s] || ""; } });
  }
  if (info.guided && needsPhone()) watchPhone();
  ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${API}/ws`);
  ws.binaryType = "arraybuffer";
  ws.onopen = () => { send({ type: "start", barge_in: bargeIn }); setStatus("connecting…"); };
  ws.onmessage = (e) => (typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : play(e.data));
  ws.onclose = () => { if (!ended) dropped(); };
}

function animate() {
  if (!analyser) return;
  const data = new Uint8Array(analyser.fftSize);
  analyser.getByteTimeDomainData(data);
  let sum = 0; for (const v of data) sum += ((v - 128) / 128) ** 2;
  $("avatar").style.setProperty("--talk", (1 + Math.min(Math.sqrt(sum / data.length) * 4, 0.35)).toFixed(3));
  raf = requestAnimationFrame(animate);
}

function startClock(maxMinutes, elapsed) {
  startedAt = Date.now() - (elapsed || 0) * 1000;
  clearInterval(clockTimer);
  clockTimer = setInterval(() => {
    const left = Math.max(0, maxMinutes * 60 - (Date.now() - startedAt) / 1000);
    $("clock").textContent = `${Math.floor(left / 60)}:${String(Math.floor(left % 60)).padStart(2, "0")} left`;
  }, 1000);
}

function bubble(cls, who) {
  const el = document.createElement("div");
  el.className = "msg " + cls;
  el.innerHTML = `<div class="who">${escapeHtml(who)}</div><div class="text"></div>`;
  $("chat").appendChild(el); $("chat").scrollTop = $("chat").scrollHeight;
  return el;
}
function youBubble() { if (!youMsg) { youMsg = bubble("you", info.name || "You"); youMsg.finals = []; lastYou = youMsg; } return youMsg; }
function renderYou(partial = "") {
  const b = youBubble();
  const html = escapeHtml(b.finals.join(" ")) + (partial ? ` <span class="partial">${escapeHtml(partial)}</span>` : "");
  b.querySelector(".text").innerHTML = html;
  caption($("you-label").textContent, html);
}

function onEvent(m) {
  switch (m.type) {
    case "ready": setStatus("interviewer thinking", "thinking"); startClock(m.max_minutes, m.elapsed_s); break;
    case "notice": showError("call-error", m.message); break;
    case "vad":
      if (m.state === "start") { setStatus("you're speaking", "talking"); youBubble(); }
      tile("you-tile", m.state === "start"); break;
    case "partial": renderYou(m.text); break;
    case "final": if (m.text) { youBubble().finals.push(m.text); renderYou(); } break;
    case "reply_start":
      if (youMsg && !youMsg.finals.length) { youMsg.remove(); if (lastYou === youMsg) lastYou = null; }
      youMsg = null; playTurn = m.turn; audioDone = false;
      themMsgs[m.turn] = bubble("them", "Interviewer");
      setStatus("interviewer thinking", "thinking"); break;
    case "reply_delta": { // the raw text can carry the interviewer's hidden tags ([[Q2]], [[END]]): never shown
      const t = themMsgs[m.turn]?.querySelector(".text");
      if (t) { t.dataset.raw = (t.dataset.raw || "") + m.text; t.textContent = t.dataset.raw.replace(/\[\[[^\]]*(\]\]|$)/g, "").replace(/\s{2,}/g, " ").trimStart(); }
      break;
    }
    case "reply_done": {
      const b = themMsgs[m.turn]; if (b) b.querySelector(".text").textContent = m.text;
      if (playing && m.turn === playTurn) caption($("them-label").textContent, escapeHtml(m.text));
      break;
    }
    case "speaking": {
      setStatus("interviewer speaking", "speaking"); tile("them-tile", true); tile("you-tile", false);
      const b = themMsgs[m.turn];
      caption($("them-label").textContent, b ? escapeHtml(b.querySelector(".text").textContent) : "");
      break;
    }
    case "reply_audio_done":
      if (m.turn === playTurn) { audioDone = true; if (playing) checkDone(); else setStatus("listening", "listening"); }
      break;
    case "stop_audio": stopAudio(); break;
    case "reply_cancelled": {
      const b = themMsgs[m.turn];
      if (b && !m.heard) b.classList.add("dropped");
      if (!m.heard && lastYou) youMsg = lastYou;
      setStatus("listening", "listening"); break;
    }
    case "error": showError("call-error", m.message); break;
    case "end": finish(m.reason); break;
  }
}

function play(buf) {
  if (!ctx) return;
  const i16 = new Int16Array(buf), f32 = new Float32Array(i16.length);
  for (let i = 0; i < i16.length; i++) f32[i] = i16[i] / 32768;
  const ab = ctx.createBuffer(1, f32.length, 16000);
  ab.copyToChannel(f32, 0);
  const s = ctx.createBufferSource();
  s.buffer = ab; s.connect(outBus);
  const t = Math.max(ctx.currentTime + 0.03, nextTime);
  s.start(t); nextTime = t + ab.duration;
  sources.push(s);
  s.onended = () => { sources = sources.filter((x) => x !== s); checkDone(); };
  if (!playing) { playing = true; setMuted(!bargeIn); send({ type: "playback", state: "started", turn: playTurn }); }
}

function checkDone() {
  if (playing && audioDone && sources.length === 0) {
    playing = false; setMuted(false);
    send({ type: "playback", state: "ended", turn: playTurn });
    setStatus("listening", "listening"); tile("them-tile", false);
  }
}

function stopAudio() {
  for (const s of sources) { s.onended = null; try { s.stop(); } catch (_) { /* already stopped */ } }
  sources = []; nextTime = 0; playing = false; setMuted(false); tile("them-tile", false);
}

async function teardown() {
  stopAudio();
  cancelAnimationFrame(raf); clearInterval(clockTimer); clearInterval(callPhonePoll); $("phone-alert").hidden = true;
  proctor?.stop(); proctor = null;
  if (recorder) { const r = recorder; recorder = null; await r.stop(); }
  if (ws && ws.readyState <= 1) ws.close();
  if (stream) stream.getTracks().forEach((t) => t.stop());
  if (ctx) ctx.close();
  ws = ctx = mic = stream = null;
  if (document.fullscreenElement) document.exitFullscreen().catch(() => {});
}

async function finish(reason) {
  if (ended) return;
  ended = true;
  setStatus("ending…");
  $("rec").hidden = true; $("clock").textContent = "";
  const errors = { consent_needed: true, already_open: true, not_joinable: true, second_camera_needed: true };
  await teardown();
  if (errors[reason]) { $("closed-text").textContent = $("call-error").textContent || "This interview can't start."; show("closed"); return; }
  $("done-text").textContent = reason === "complete" ? "The interview is complete. Thank you for your time."
    : "The interview has ended. Your answers so far have been submitted.";
  show("done"); backLink("done-back");
  if (info.candidate_sees_report) pollReport();
}

async function dropped() {
  // the connection broke: the server holds the interview for 2 minutes; try to rejoin
  if (ended) return;
  setStatus("reconnecting…", "thinking");
  stopAudio();
  for (let i = 0; i < 12 && !ended; i++) {
    await new Promise((r) => setTimeout(r, 2500));
    try {
      const now = await api("/info");
      if (!now.can_rejoin && now.status === "in_progress") continue; // the server hasn't seen the drop yet
      if (!now.can_rejoin) break;
      ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}${API}/ws`);
      ws.binaryType = "arraybuffer";
      ws.onopen = () => send({ type: "start", barge_in: bargeIn });
      ws.onmessage = (e) => (typeof e.data === "string" ? onEvent(JSON.parse(e.data)) : play(e.data));
      ws.onclose = () => { if (!ended) dropped(); };
      return;
    } catch (_) { /* offline: keep trying */ }
  }
  finish("disconnected");
}

async function pollReport() {
  $("done-text").textContent += " Your report is being prepared…";
  for (let i = 0; i < 90; i++) {
    try {
      const r = await fetch(`${API}/report`);
      if (r.status === 200) { renderReport(await r.json()); return; }
      if (r.status !== 202) return;
    } catch (_) { /* retry */ }
    await new Promise((res) => setTimeout(res, 5000));
  }
}

function renderReport(d) {
  const r = d.report;
  $("done-text").textContent = "Here is your report.";
  $("r-score").textContent = r.overall == null ? "–" : Math.round(r.overall);
  $("r-readiness").textContent = r.readiness;
  $("r-confidence").textContent = `confidence: ${r.confidence}`;
  $("r-summary").textContent = r.summary;
  $("r-strengths").innerHTML = (r.strengths || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("");
  $("r-improvements").innerHTML = (r.improvements || []).map((s) => `<li>${escapeHtml(s)}</li>`).join("");
  if (d.pdf_url) $("r-pdf").href = d.pdf_url; else $("r-pdf").hidden = true;
  $("report").hidden = false;
}

$("resume").onchange = uploadResume;
$("check").onclick = checkDevices;
$("agree").onclick = agree;
$("devices-next").onclick = nextStep;
$("net-again").onclick = runNetwork;
$("net-next").onclick = nextStep;
$("phone-next").onclick = nextStep;
document.querySelectorAll("#setup .back").forEach((b) => (b.onclick = prevStep));
$("start").onclick = start;
$("stop").onclick = () => { if (confirm("End the interview now?")) send({ type: "stop" }); };
load();
