// The host's console: start an interview, follow every interview, read a report. It talks to the same API a host
// backend uses (/v1/interviews), with the API key the operator types in (kept in this browser's localStorage).
// Every value from the server is escaped before it reaches the page.

const $ = (id) => document.getElementById(id);
const BASE = location.pathname.replace(/\/$/, "");  // "" at the root, "/prefix" when mounted under a prefix
const KEY_STORE = "aiInterview.key";
const LINK_STORE = "aiInterview.links";  // join links of interviews made in this browser: the server keeps only a hash
const ACTIVE = new Set(["created", "in_progress", "interrupted", "processing"]);
const STATUS = { created: "Not started", in_progress: "In progress", interrupted: "Dropped (can rejoin)",
                 processing: "Scoring", completed: "Completed", failed: "Failed", cancelled: "Cancelled",
                 expired: "Link expired" };

const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pretty = (k) => String(k).replace(/_/g, " ").replace(/^./, (c) => c.toUpperCase());
const num = (v) => (v === null || v === undefined ? "–" : Math.round(v));
const mmss = (s) => `${Math.floor((s || 0) / 60)}:${String(Math.floor((s || 0) % 60)).padStart(2, "0")}`;
const duration = (s) => (s < 60 ? `${Math.round(s || 0)} s` : `${Math.round(s / 60)} min`);
const when = (iso) => (iso ? new Date(iso).toLocaleString([], { dateStyle: "medium", timeStyle: "short" }) : "");
const links = () => JSON.parse(localStorage.getItem(LINK_STORE) || "{}");

let timer = null;

// ---- the API ---------------------------------------------------------------------------------------------------

class ApiError extends Error {
  constructor(status, code, message) { super(message); this.status = status; this.code = code; }
}

async function api(path, { method = "GET", body } = {}) {
  const headers = { Authorization: `Bearer ${localStorage.getItem(KEY_STORE) || ""}` };
  if (body !== undefined) headers["Content-Type"] = "application/json";
  const r = await fetch(BASE + path, { method, headers, body: body === undefined ? undefined : JSON.stringify(body) });
  const data = r.headers.get("content-type")?.includes("json") ? await r.json() : null;
  if (!r.ok) {
    const e = data?.error || {};
    const details = (e.details || []).map((d) => `${d.field}: ${d.message}`).join("\n");
    throw new ApiError(r.status, e.code || "", [e.message || `HTTP ${r.status}`, details].filter(Boolean).join("\n"));
  }
  return data;
}

function keyState(ok) {
  $("key-dot").className = "dot " + (ok === true ? "ok" : ok === false ? "bad" : "");
  $("key-dot").title = ok === true ? "API key accepted" : ok === false ? "API key refused" : "No API key";
}

// ---- new interview ---------------------------------------------------------------------------------------------

function requestBody() {
  const v = (id) => $(id).value.trim();
  const body = {
    role: v("f-role"), level: v("f-level"), company: v("f-company"), mock: $("f-mock").checked,
    candidate: { name: v("f-name"), ref: v("f-ref") },
    job_description: v("f-jd"), focus: v("f-focus"), language: v("f-language"),
    questions: Number(v("f-questions") || 4), max_minutes: Number(v("f-minutes") || 30),
    custom_questions: v("f-custom").split("\n").map((s) => s.trim()).filter(Boolean),
    proctoring: $("f-proctoring").checked, recording: $("f-recording").checked,
    require_consent: $("f-require").checked, candidate_sees_report: $("f-sees").checked,
    second_camera: $("f-phone").checked, terms_url: v("f-terms"), privacy_url: v("f-privacy"),
    metadata: { source: "console" },
  };
  if (v("f-webhook")) body.webhook_url = v("f-webhook");
  return body;
}

async function create(ev) {
  ev.preventDefault();
  $("create-error").hidden = true;
  $("create").disabled = true;
  $("create-status").textContent = "Creating…";
  try {
    const body = requestBody();
    const launch = await api("/v1/interviews", { method: "POST", body });
    keyState(true);
    const file = $("f-resume").files[0];
    if (file) {
      $("create-status").textContent = "Reading the resume…";
      const form = new FormData();
      form.append("file", file);
      const r = await fetch(new URL(launch.join_url).pathname + "/resume", { method: "POST", body: form });
      if (!r.ok) {
        const e = (await r.json().catch(() => ({}))).error || {};
        showError("create-error", `The interview was created, but the resume wasn't added: ${e.message || r.status}`);
      }
    }
    const saved = links();
    saved[launch.interview_id] = launch.join_url;
    localStorage.setItem(LINK_STORE, JSON.stringify(saved));
    $("made-who").textContent = `${body.candidate.name || "Candidate"} · ${body.role}${body.mock ? " · mock" : body.company ? " · " + body.company : ""}`;
    $("made-link").textContent = launch.join_url;
    $("made-open").href = launch.join_url;
    $("made-expiry").textContent = `Link valid until ${when(launch.expires_at)}`;
    $("made").hidden = false;
    $("f-resume").value = "";
    await refresh();
  } catch (e) {
    if (e.status === 401) keyState(false);
    showError("create-error", e.status === 401 ? "The API key was refused. Enter AI_INTERVIEW_API_KEY from AiInterview/.env above." : e.message);
  } finally {
    $("create").disabled = false;
    $("create-status").textContent = "";
  }
}

function showError(id, message) { $(id).textContent = message; $(id).hidden = false; }

// ---- the list --------------------------------------------------------------------------------------------------

function row(iv) {
  const saved = links()[iv.interview_id];
  const who = iv.candidate?.name || iv.candidate?.ref || "Candidate";
  const tag = iv.mock ? '<span class="tag">mock</span>' : "";
  const company = iv.company ? `<div class="meta">${esc(iv.company)}</div>` : "";
  const score = iv.result ? `<span class="score">${num(iv.result.overall)}</span><div class="meta">${esc(iv.result.readiness)}</div>` : '<span class="muted">–</span>';
  const actions = [];
  if (iv.status === "completed") actions.push(`<button class="small primary" data-report="${esc(iv.interview_id)}">Report</button>`);
  if (saved && ["created", "interrupted"].includes(iv.status)) {
    actions.push(`<a class="btn small" href="${esc(saved)}" target="_blank" rel="noopener">Open</a>`);
    actions.push(`<button class="small" data-copy="${esc(saved)}">Copy link</button>`);
  }
  if (iv.status === "created") actions.push(`<button class="small danger" data-cancel="${esc(iv.interview_id)}">Cancel</button>`);
  if (iv.status === "failed") actions.push(`<button class="small" data-reprocess="${esc(iv.interview_id)}">Retry report</button>`);
  const err = iv.status === "failed" && iv.error ? `<div class="meta" title="${esc(iv.error)}">${esc(iv.error.slice(0, 60))}</div>` : "";
  return `<tr>
    <td><div class="who">${esc(who)}${tag}</div>${company}</td>
    <td>${esc(iv.role)}<div class="meta">${esc(pretty(iv.level))} · ${esc(when(iv.created_at))}</div></td>
    <td><span class="pill ${esc(iv.status)}">${esc(STATUS[iv.status] || iv.status)}</span>${err}</td>
    <td>${score}</td>
    <td class="actions">${actions.join("")}</td></tr>`;
}

async function refresh() {
  try {
    const { interviews } = await api("/v1/interviews?limit=100");
    keyState(true);
    $("list-error").hidden = true;
    $("rows").innerHTML = interviews.map(row).join("");
    $("empty").hidden = interviews.length > 0;
    $("list-status").textContent = `updated ${new Date().toLocaleTimeString([], { timeStyle: "short" })}`;
    schedule(interviews.some((iv) => ACTIVE.has(iv.status)) ? 5000 : 30000);
  } catch (e) {
    if (e.status === 401) {
      keyState(false);
      $("rows").innerHTML = "";
      $("empty").hidden = true;
      showError("list-error", "Enter the API key (AI_INTERVIEW_API_KEY in AiInterview/.env) at the top right.");
    } else {
      showError("list-error", e.message);
      schedule(15000);
    }
  }
}

function schedule(ms) {
  clearTimeout(timer);
  timer = setTimeout(() => { if (!document.hidden) refresh(); else schedule(ms); }, ms);
}

async function onListClick(ev) {
  const b = ev.target.closest("button");
  if (!b) return;
  try {
    if (b.dataset.report) await showReport(b.dataset.report);
    else if (b.dataset.copy) { await navigator.clipboard.writeText(b.dataset.copy); flash(b, "Copied"); }
    else if (b.dataset.cancel) {
      if (!confirm("Cancel this interview? Its link will stop working.")) return;
      await api(`/v1/interviews/${b.dataset.cancel}/cancel`, { method: "POST" });
      await refresh();
    } else if (b.dataset.reprocess) {
      await api(`/v1/interviews/${b.dataset.reprocess}/reprocess`, { method: "POST" });
      await refresh();
    }
  } catch (e) { showError("list-error", e.message); }
}

function flash(button, text) {
  const was = button.textContent;
  button.textContent = text;
  setTimeout(() => { button.textContent = was; }, 1200);
}

// ---- the report ------------------------------------------------------------------------------------------------

const list = (items) => (items?.length ? `<ul class="tight">${items.map((s) => `<li>${esc(s)}</li>`).join("")}</ul>` : '<p class="muted">–</p>');

function question(q) {
  const points = (q.expected_points || []).map((p) => `<li><span class="cov ${esc(p.status)}">${esc(p.status)}</span> ${esc(p.point)}${p.quote ? ` <span class="muted">“${esc(p.quote)}”</span>` : ""}</li>`).join("");
  const flags = (q.red_flags || []).map((f) => `<div class="flag">${esc(pretty(f.kind))}: ${esc(f.detail)}</div>`).join("");
  return `<details class="q"><summary><strong>Q${esc(q.n)}</strong> <span>${esc(q.question)}</span><span class="qs">${num(q.score)}</span></summary>
    <div class="quote">${esc(q.answer || "(no answer)")}</div>
    <p><strong>${esc(q.verdict || "")}</strong></p>
    ${points ? `<h3>Expected points</h3><ul class="tight">${points}</ul>` : ""}
    ${flags}
    ${q.stronger_answer ? `<h3>A stronger answer</h3><p>${esc(q.stronger_answer)}</p>` : ""}
  </details>`;
}

async function showReport(id) {
  const out = await api(`/v1/interviews/${id}/report`);
  const r = out.report;
  const p = out.proctoring;
  const files = out.files || {};
  const dims = Object.entries(r.dimensions || {}).map(([k, v]) =>
    `<span>${esc(pretty(k))}</span><span class="bar"><i style="width:${Math.max(0, Math.min(100, v ?? 0))}%"></i></span><span>${num(v)}</span>`).join("");
  const jd = (r.jd_coverage || []).map((c) => `<li><span class="cov ${esc(c.status)}">${esc(pretty(c.status))}</span> ${esc(c.requirement)}${c.evidence ? ` <span class="muted">— ${esc(c.evidence)}</span>` : ""}</li>`).join("");
  const plan = (r.improvement_plan?.focus_areas || []).map((f) =>
    `<li><strong>${esc(f.area)}</strong> (${num(f.current)} → ${num(f.target)}, ${esc(f.weeks || "")}): ${esc(f.why || "")}${list(f.actions)}</li>`).join("");
  const proctor = p === null || p === undefined ? '<p class="muted">Proctoring was off.</p>'
    : !p.consented ? '<p class="muted">The candidate didn\'t consent to proctoring.</p>'
    : (p.flags?.length ? p.flags.map((f) => `<div class="flag"><strong>${esc(pretty(f.rule))}</strong>: ${esc(f.summary)} (${esc(f.events)}×)</div>`).join("") : '<p class="muted">No flags.</p>')
      + (p.signals?.length ? `<p class="muted">${p.signals.map((s) => `${esc(s.label)}: ${esc(s.count)}`).join(" · ")}</p>` : "");
  const rec = files.recording
    ? `<video controls preload="metadata" src="${esc(files.recording.url)}"></video>`
    : `<p class="muted">No recording (${esc(out.recording?.status || "off")}).</p>`;
  const sc = out.second_camera;
  const phone = !sc ? '<p class="muted">Not used.</p>'
    : `<p class="muted">${esc(sc.snapshots?.length || 0)} pictures · disconnected ${esc(sc.gaps || 0)}× (${esc(Math.round(sc.disconnected_s || 0))} s in total)</p>`
      + `<div class="shots">${(sc.snapshots || []).map((x) => `<a href="${esc(x.url)}" target="_blank" rel="noopener"><img loading="lazy" src="${esc(x.url)}" alt=""><span>${esc(mmss(x.offset_s))}</span></a>`).join("")}</div>`;
  const fileLinks = Object.entries(files).map(([k, f]) => `<a class="btn small" href="${esc(f.url)}" target="_blank" rel="noopener">${esc(pretty(k))}</a>`).join("");
  const who = out.candidate?.name || out.candidate?.ref || "Candidate";

  $("r-title").textContent = `Report · ${who} · ${out.role}${out.mock ? " · mock" : out.company ? " · " + out.company : ""}`;
  $("r-body").innerHTML = `
    <div class="big">
      <div class="num">${num(r.overall)}<small> / 100</small></div>
      <div><strong>${esc(r.readiness)}</strong><div class="muted">confidence ${esc(r.confidence)} · ${esc(duration(out.duration_s))} · ended: ${esc(out.end_reason)}</div></div>
    </div>
    <p>${esc(r.summary)}</p>
    ${r.score_notes?.length ? `<h3>Notes on the score</h3>${list(r.score_notes)}` : ""}
    <div class="cols">
      <div><h3>Scores</h3><div class="bars">${dims}</div></div>
      <div><h3>Recommendation</h3><p>${esc(r.recommendation)}</p></div>
      <div><h3>Strengths</h3>${list(r.strengths)}</div>
      <div><h3>To improve</h3>${list(r.improvements)}</div>
    </div>
    <h3>Questions</h3>${(r.per_question || []).map(question).join("") || '<p class="muted">No answers.</p>'}
    <div class="cols">
      <div><h3>Job description coverage</h3>${jd ? `<ul class="tight">${jd}</ul>` : '<p class="muted">No job description.</p>'}</div>
      <div><h3>Proctoring</h3>${proctor}</div>
    </div>
    ${plan ? `<h3>Improvement plan</h3><ol class="tight">${plan}</ol>` : ""}
    <h3>Recording</h3>${rec}
    <h3>Phone camera</h3>${phone}
    <h3>Files</h3><div class="files">${fileLinks}</div>
    <p class="muted">File links are valid for an hour; reopen the report for fresh ones.</p>`;
  $("report").hidden = false;
  $("report").scrollIntoView({ behavior: "smooth" });
}

// ---- start -----------------------------------------------------------------------------------------------------

$("key").value = localStorage.getItem(KEY_STORE) || "";
$("key-save").onclick = () => { localStorage.setItem(KEY_STORE, $("key").value.trim()); refresh(); };
$("key").addEventListener("keydown", (e) => { if (e.key === "Enter") $("key-save").click(); });
$("form").addEventListener("submit", create);
$("made-copy").onclick = async () => { await navigator.clipboard.writeText($("made-link").textContent); flash($("made-copy"), "Copied"); };
$("rows").addEventListener("click", onListClick);
$("refresh").onclick = refresh;
$("r-close").onclick = () => { $("report").hidden = true; };
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
keyState(localStorage.getItem(KEY_STORE) ? undefined : null);
refresh();
