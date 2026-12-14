// Microphone -> 16 kHz mono 16-bit PCM in 100 ms frames (3,200 bytes), plus a level for the meter.
// Downsampling averages the input samples that fall into each output sample (a simple low-pass).
// While muted (the interviewer is talking and interrupting is off) it sends silence, so the stream stays open.
class Mic16k extends AudioWorkletProcessor {
  constructor() {
    super();
    this.step = sampleRate / 16000;
    this.acc = 0; this.sum = 0; this.n = 0;
    this.out = new Int16Array(1600); this.len = 0;
    this.peak = 0; this.muted = false;
    this.port.onmessage = (e) => { if ("muted" in e.data) this.muted = e.data.muted; };
  }

  process(inputs) {
    const ch = inputs[0] && inputs[0][0];
    if (!ch) return true;
    for (let i = 0; i < ch.length; i++) {
      this.sum += ch[i]; this.n++; this.acc += 1;
      if (this.acc >= this.step) {
        this.acc -= this.step;
        let v = this.muted ? 0 : this.sum / this.n;
        this.sum = 0; this.n = 0;
        v = Math.max(-1, Math.min(1, v));
        this.peak = Math.max(this.peak, Math.abs(v));
        this.out[this.len++] = v < 0 ? v * 0x8000 : v * 0x7fff;
        if (this.len === this.out.length) {
          const pcm = this.out.buffer.slice(0);
          this.port.postMessage({ pcm, level: this.peak }, [pcm]);
          this.len = 0; this.peak = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("mic-16k", Mic16k);
