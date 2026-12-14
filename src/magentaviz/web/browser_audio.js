const sampleRate = 48000;
const framesPerBlock = 1920;
const bytesPerBlock = framesPerBlock * 4;

export class BrowserAudio {
  context = null;
  enabled = false;
  connection = null;
  queued = new Set();
  nextTime = 0;
  playbackLead = 0.060;

  get needsGesture() {
    return this.enabled && this.context?.state !== 'running';
  }

  async unlock() {
    if (!this.context) {
      this.context = new AudioContext({latencyHint: 'interactive'});
      this.context.addEventListener('statechange', () => this.sync());
    }
    if (this.context.state !== 'running') await this.context.resume();
    this.sync();
  }

  setEnabled(enabled) {
    this.enabled = enabled;
    this.sync();
  }

  setBuffer(milliseconds) {
    const lead = milliseconds / 1000;
    if (lead === this.playbackLead) return;
    this.playbackLead = lead;
    this.clear();
  }

  sync() {
    if (!this.enabled || this.needsGesture) {
      this.connection?.abort();
      this.connection = null;
      this.clear();
    } else if (!this.connection) {
      this.connection = new AbortController();
      this.read(this.connection.signal);
    }
  }

  clear() {
    for (const source of this.queued) source.stop();
    this.queued.clear();
    this.nextTime = 0;
  }

  async read(signal) {
    while (!signal.aborted) {
      try {
        const response = await fetch('/api/browser-audio', {signal});
        if (!response.ok) throw new Error('Browser audio stream unavailable');
        const reader = response.body.getReader();
        const block = new Uint8Array(bytesPerBlock);
        let filled = 0;
        try {
          while (!signal.aborted) {
            const {value, done} = await reader.read();
            if (done || signal.aborted) break;
            for (let offset = 0; offset < value.length;) {
              const count = Math.min(bytesPerBlock - filled, value.length - offset);
              block.set(value.subarray(offset, offset + count), filled);
              offset += count;
              filled += count;
              if (filled === bytesPerBlock) {
                this.schedule(block);
                filled = 0;
              }
            }
          }
        } finally {
          reader.releaseLock();
        }
      } catch {
        // Reconnect if the local HTTP stream is interrupted.
      }
      if (!signal.aborted) await new Promise(resolve => setTimeout(resolve, 500));
    }
  }

  schedule(block) {
    const now = this.context.currentTime;
    if (this.nextTime > now + this.playbackLead + 0.140) return;
    if (this.nextTime < now + 0.005) this.nextTime = now + this.playbackLead;
    const audio = this.context.createBuffer(2, framesPerBlock, sampleRate);
    const pcm = new DataView(block.buffer);
    for (let channel = 0; channel < 2; channel++) {
      const samples = audio.getChannelData(channel);
      for (let i = 0; i < samples.length; i++) {
        samples[i] = pcm.getInt16(i * 4 + channel * 2, true) / 32768;
      }
    }
    const source = this.context.createBufferSource();
    source.buffer = audio;
    source.connect(this.context.destination);
    this.queued.add(source);
    source.onended = () => {
      source.disconnect();
      this.queued.delete(source);
    };
    source.start(this.nextTime);
    this.nextTime += audio.duration;
  }
}
