/**
 * Automatic 3-second countdown controller with stability verification
 * and optional synthesized Web Audio activation chime.
 */

export class CountdownController {
  constructor({ durationMs = 3000, missingGraceMs = 750 } = {}) {
    this.durationMs = durationMs;
    this.missingGraceMs = missingGraceMs;
    this.active = false;
    this.startTime = 0;
    this.missingSince = 0;
    this.soundEnabled = true;
    this._audioCtx = null;
    this._lastDigit = null;
  }

  start(now) {
    this.active = true;
    this.startTime = now;
    this.missingSince = 0;
    this._lastDigit = 3;
    this.playTick(520, 0.045);
  }

  cancel() {
    this.active = false;
    this.startTime = 0;
    this.missingSince = 0;
    this._lastDigit = null;
  }

  update(now, clothPresent) {
    if (!this.active) return { status: "idle", progress: 0, remainingSec: 3, digit: 3 };

    if (!clothPresent) {
      if (this.missingSince === 0) this.missingSince = now;
      if (now - this.missingSince >= this.missingGraceMs) {
        this.cancel();
        return { status: "cancelled", progress: 0, remainingSec: 3, digit: 3 };
      }
    } else {
      this.missingSince = 0;
    }

    const elapsed = now - this.startTime;
    const progress = Math.min(1, Math.max(0, elapsed / this.durationMs));
    const remainingSec = Math.max(0, (this.durationMs - elapsed) / 1000);
    const digit = Math.max(1, Math.ceil(remainingSec));

    if (digit !== this._lastDigit && elapsed < this.durationMs) {
      this._lastDigit = digit;
      this.playTick(digit === 1 ? 660 : 560, 0.045);
    }

    if (elapsed >= this.durationMs) {
      this.active = false;
      this.playActivationChime();
      return { status: "completed", progress: 1, remainingSec: 0, digit: 0 };
    }

    return { status: "running", progress, remainingSec, digit };
  }

  _ensureAudio() {
    if (!this.soundEnabled) return null;
    if (!this._audioCtx && (window.AudioContext || window.webkitAudioContext)) {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      this._audioCtx = new Ctx();
    }
    if (this._audioCtx && this._audioCtx.state === "suspended") {
      this._audioCtx.resume().catch(() => {});
    }
    return this._audioCtx;
  }

  playTick(freq = 540, gainPeak = 0.04) {
    const ctx = this._ensureAudio();
    if (!ctx) return;
    try {
      const osc = ctx.createOscillator();
      const gain = ctx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, ctx.currentTime);
      gain.gain.setValueAtTime(0.0001, ctx.currentTime);
      gain.gain.exponentialRampToValueAtTime(gainPeak, ctx.currentTime + 0.015);
      gain.gain.exponentialRampToValueAtTime(0.0001, ctx.currentTime + 0.14);
      osc.connect(gain);
      gain.connect(ctx.destination);
      osc.start();
      osc.stop(ctx.currentTime + 0.15);
    } catch (e) { /* audio blocked */ }
  }

  playActivationChime() {
    const ctx = this._ensureAudio();
    if (!ctx) return;
    try {
      const notes = [523.25, 659.25, 783.99, 1046.5];
      notes.forEach((freq, idx) => {
        const start = ctx.currentTime + idx * 0.06;
        const osc = ctx.createOscillator();
        const gain = ctx.createGain();
        osc.type = "triangle";
        osc.frequency.setValueAtTime(freq, start);
        gain.gain.setValueAtTime(0.0001, start);
        gain.gain.exponentialRampToValueAtTime(0.055, start + 0.02);
        gain.gain.exponentialRampToValueAtTime(0.0001, start + 0.38);
        osc.connect(gain);
        gain.connect(ctx.destination);
        osc.start(start);
        osc.stop(start + 0.4);
      });
    } catch (e) { /* audio blocked */ }
  }
}
