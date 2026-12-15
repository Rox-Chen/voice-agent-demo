class PcmCapture extends AudioWorkletProcessor {
  constructor(options) {
    super();
    this.captureClock = options?.processorOptions?.captureClock === true;
    this.width = sampleRate / 16000;
    this.remaining = this.width;
    this.sum = 0;
    this.frame = new Int16Array(512);
    this.index = 0;
  }

  process(inputs) {
    const samples = inputs[0]?.[0];
    if (!samples) return true;
    for (let index = 0; index < samples.length; index++) {
      const sample = samples[index];
      let available = 1;
      while (available > 1e-9) {
        const used = Math.min(available, this.remaining);
        this.sum += sample * used;
        available -= used;
        this.remaining -= used;
        if (this.remaining > 1e-9) continue;

        this.frame[this.index++] = Math.round(Math.max(-1, Math.min(1, this.sum / this.width)) * 32767);
        this.remaining = this.width;
        this.sum = 0;
        if (this.index === this.frame.length) {
          const pcm = this.frame.buffer;
          const message = this.captureClock ? {pcm, contextFrame: currentFrame + index + 1 - available} : pcm;
          this.port.postMessage(message, [pcm]);
          this.frame = new Int16Array(512);
          this.index = 0;
        }
      }
    }
    return true;
  }
}

registerProcessor("pcm-capture", PcmCapture);
