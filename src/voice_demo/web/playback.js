class PlaybackObserver extends AudioWorkletProcessor {
  reported = false;

  process(inputs) {
    if (this.reported) return false;
    const samples = inputs[0]?.[0];
    if (!samples) return true;

    // Ignore resampling residue below one PCM16 step.
    const first = samples.findIndex(sample => Math.abs(sample) >= 1 / 32768);
    if (first < 0) return true;
    this.reported = true;
    this.port.postMessage(currentFrame + first);
    return false;
  }
}

registerProcessor("playback-observer", PlaybackObserver);
