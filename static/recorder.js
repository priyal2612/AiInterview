// The interview recording (only with the candidate's consent): MediaRecorder in this browser over the camera picture
// and BOTH voices (the candidate's microphone and the interviewer, mixed by interview.js), uploaded in order, one
// piece every 5 s, while the interview runs. The server joins the pieces into recording.webm in the bucket.
// A piece that can't be uploaded after retries stops the recording (a gap would make the rest unplayable).

const PIECE_MS = 5000;
const TYPES = ["video/webm;codecs=vp8,opus", "video/webm", "audio/webm;codecs=opus", "audio/webm"];

export function startRecording({ stream, api, onStatus = () => {} }) {
  if (typeof MediaRecorder === "undefined") { onStatus("unsupported"); return { stop: async () => {} }; }
  const video = stream.getVideoTracks().length > 0;
  const mimeType = TYPES.filter((t) => video || t.startsWith("audio")).find((t) => MediaRecorder.isTypeSupported(t));
  const recorder = new MediaRecorder(stream, { ...(mimeType ? { mimeType } : {}), videoBitsPerSecond: 600_000 });
  let seq = 0, broken = false, chain = Promise.resolve(), finished = null;

  const upload = async (piece, n) => {
    for (let attempt = 0; attempt < 4 && !broken; attempt++) {
      try {
        const r = await fetch(`${api}/recording?seq=${n}`, {
          method: "POST", body: piece, headers: { "Content-Type": piece.type || mimeType || "video/webm" } });
        if (r.ok) return;
        if (r.status < 500) break; // no consent, closed, out of order: retrying won't help
      } catch (_) { /* network: retry */ }
      await new Promise((res) => setTimeout(res, 1000 * (attempt + 1)));
    }
    broken = true;
    onStatus("failed");
    if (recorder.state !== "inactive") recorder.stop();
  };

  recorder.ondataavailable = (e) => {
    if (!e.data.size || broken) return;
    const n = seq++;
    chain = chain.then(() => upload(e.data, n));
  };
  const done = new Promise((resolve) => {
    recorder.onstop = () => {
      chain = chain.then(async () => {
        if (!broken) {
          try { await fetch(`${api}/recording/finish`, { method: "POST" }); } catch (_) { /* the server waits */ }
          onStatus("stopped");
        }
        resolve();
      });
    };
  });
  recorder.start(PIECE_MS);
  onStatus("recording");
  return {
    stop: () => {
      if (!finished) {
        if (recorder.state !== "inactive") recorder.stop();
        finished = done;
      }
      return finished;
    },
  };
}
