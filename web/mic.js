// The recording context runs at 16 kHz. Batch render quanta so a short
// main-thread stall while drawing never loses input samples.
class Microphone extends AudioWorkletProcessor {
  constructor() {
    super();
    this.pcm = new Float32Array(512); // one mic level every 32 ms
    this.used = 0;
  }
  process([channels]) {
    const mono = channels[0];
    if (!mono) return true;
    for (const sample of mono) {
      this.pcm[this.used++] = sample;
      if (this.used === this.pcm.length) {
        this.port.postMessage(this.pcm);
        this.used = 0;
      }
    }
    return true;
  }
}
registerProcessor('microphone', Microphone);
