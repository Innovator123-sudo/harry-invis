/**
 * Browser Web Speech API (SpeechSynthesis) voice guide.
 * Handles deduplication, immediate stage switching, mute toggle,
 * and automatic unlock fallback when browsers require user gesture before audio.
 */

export class VoiceGuide {
  constructor() {
    this.supported = typeof window !== "undefined" && "speechSynthesis" in window && typeof SpeechSynthesisUtterance !== "undefined";
    this.enabled = true;
    this.blocked = false;
    this.lastText = "";
    this.lastSpokenAt = 0;
    this.pendingText = "";
    this.selectedVoice = null;
    this.onBlockedChange = null;

    if (this.supported) {
      this._pickVoice();
      if (window.speechSynthesis.addEventListener) {
        window.speechSynthesis.addEventListener("voiceschanged", () => this._pickVoice());
      }
    }
  }

  _pickVoice() {
    if (!this.supported) return;
    const voices = window.speechSynthesis.getVoices();
    if (!voices || !voices.length) return;
    this.selectedVoice =
      voices.find(v => /en(-|_)(US|GB)/i.test(v.lang) && /natural|google|microsoft/i.test(v.name)) ||
      voices.find(v => /^en/i.test(v.lang)) ||
      voices[0];
  }

  setEnabled(flag) {
    this.enabled = Boolean(flag);
    if (!this.enabled && this.supported) {
      try { window.speechSynthesis.cancel(); } catch (e) {}
    } else if (this.enabled && this.pendingText) {
      this.speak(this.pendingText, { force: true });
    }
  }

  speak(text, { force = false, minRepeatMs = 4500 } = {}) {
    if (!text) return;
    this.pendingText = text;
    if (!this.supported || !this.enabled) return;

    const now = performance.now();
    if (!force && text === this.lastText && now - this.lastSpokenAt < minRepeatMs) {
      return;
    }

    try {
      window.speechSynthesis.cancel();
      const utt = new SpeechSynthesisUtterance(text);
      if (this.selectedVoice) utt.voice = this.selectedVoice;
      utt.rate = 1.0;
      utt.pitch = 1.0;
      utt.volume = 1.0;

      utt.onstart = () => {
        if (this.blocked) {
          this.blocked = false;
          if (typeof this.onBlockedChange === "function") this.onBlockedChange(false);
        }
      };

      utt.onerror = ev => {
        if (ev && (ev.error === "not-allowed" || ev.error === "synthesis-failed")) {
          this.blocked = true;
          if (typeof this.onBlockedChange === "function") this.onBlockedChange(true);
        }
      };

      this.lastText = text;
      this.lastSpokenAt = now;
      window.speechSynthesis.speak(utt);
    } catch (e) {
      this.blocked = true;
      if (typeof this.onBlockedChange === "function") this.onBlockedChange(true);
    }
  }

  unlockAndReplay() {
    if (!this.supported || !this.enabled) return;
    if (this.blocked && this.pendingText) {
      this.blocked = false;
      if (typeof this.onBlockedChange === "function") this.onBlockedChange(false);
      this.speak(this.pendingText, { force: true });
    }
  }

  stop() {
    if (this.supported) {
      try { window.speechSynthesis.cancel(); } catch (e) {}
    }
  }
}
