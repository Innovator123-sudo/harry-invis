/**
 * Frame timing, segmentation rate throttling, and adaptive performance governor.
 */

export class PerformanceMonitor {
  constructor() {
    this.avgFrameMs = 16.7;
    this.lastFrameTs = 0;
    this.mlDurationMs = 0;
    this.mlTargetFps = 12; /* Start around 12 fps for AI segmentation */
    this.lastMlTimestamp = 0;
    this.tier = 0; /* 0 = 480w/320p+, 1 = 360w, 2 = 256w */
    this.qualityBad = 0;
    this.qualityGood = 0;
    this.onTierChange = null;
  }

  reset(now) {
    this.lastFrameTs = now;
    this.avgFrameMs = 16.7;
    this.qualityBad = 0;
    this.qualityGood = 0;
  }

  tick(now) {
    const dt = now - this.lastFrameTs;
    this.lastFrameTs = now;
    if (dt > 0 && dt < 500) {
      this.avgFrameMs = this.avgFrameMs * 0.9 + dt * 0.1;
      this._govern(dt);
    }
    return dt;
  }

  shouldRunSegmentation(now) {
    const minIntervalMs = 1000 / this.mlTargetFps;
    if (now - this.lastMlTimestamp >= minIntervalMs) {
      this.lastMlTimestamp = now;
      return true;
    }
    return false;
  }

  _govern(dt) {
    if (dt > 36) {
      this.qualityBad++;
      this.qualityGood = 0;
    } else if (dt < 20) {
      this.qualityGood++;
      this.qualityBad = 0;
    } else {
      this.qualityBad = 0;
      this.qualityGood = 0;
    }

    if (this.qualityBad > 90) {
      this.qualityBad = 0;
      if (this.tier < 2) {
        this.tier++;
        this.mlTargetFps = Math.max(8, this.mlTargetFps - 2);
        if (typeof this.onTierChange === "function") this.onTierChange(this.tier);
      } else {
        this.mlTargetFps = Math.max(6, this.mlTargetFps - 2);
      }
    } else if (this.qualityGood > 240) {
      this.qualityGood = 0;
      if (this.tier > 0) {
        this.tier--;
        this.mlTargetFps = Math.min(15, this.mlTargetFps + 2);
        if (typeof this.onTierChange === "function") this.onTierChange(this.tier);
      }
    }
  }

  getProcLongSide() {
    if (this.tier === 0) return 426; /* ~426x240 / up to 640x360 tier */
    if (this.tier === 1) return 320;
    return 240;
  }

  getFps() {
    return this.avgFrameMs > 0 ? Math.round(1000 / this.avgFrameMs) : 0;
  }
}
