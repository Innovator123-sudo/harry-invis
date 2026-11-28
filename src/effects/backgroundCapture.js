
import { clamp } from "../vision/colorCalibration.js";

export const BG_CAPTURE_FRAMES = 16;
const SESSION_CACHE_KEY = "veilcast.sessionCache.v3";

export class BackgroundCaptureManager {
  constructor() {
    this.bgCanvas = document.createElement("canvas");
    this.bgCtx = this.bgCanvas.getContext("2d");
    this.bgWorkCanvas = document.createElement("canvas");
    this.bgWorkCtx = this.bgWorkCanvas.getContext("2d", { willReadFrequently: true });
    this.bgImageData = null;
    this.bgWorkData = null;
    this.bgAcc = null;
    this.captureCount = 0;
    this.dispW = 0;
    this.dispH = 0;
    this.workW = 0;
    this.workH = 0;

    this._noiseAccum = 0;
    this._noiseSamples = 0;

    this.envConfig = {
      meanLuma: 128,
      sensorNoise: 2.5,
      fgMeanThresh: 20,
      fgMaxThresh: 30,
      tolerance: 1.05,
      softness: 2,
      grow: 2,
      shimmer: 0.16,
      profileLabel: "Balanced Lighting"
    };

    this.meta = {
      bgReady: false,
      bgTime: null,
      userReady: false,
      userTime: null,
      userCoveragePct: 0,
      clothReady: false,
      clothLabel: ""
    };
  }

  resize(dispW, dispH, workW, workH) {
    const dispChanged = dispW !== this.dispW || dispH !== this.dispH;
    this.dispW = dispW;
    this.dispH = dispH;
    this.workW = workW;
    this.workH = workH;

    if (dispChanged) {
      this.bgCanvas.width = dispW;
      this.bgCanvas.height = dispH;
      this.bgImageData = this.bgCtx.createImageData(dispW, dispH);
      this.bgAcc = new Float32Array(dispW * dispH * 3);
      this.meta.bgReady = false;
    }

    this.bgWorkCanvas.width = workW;
    this.bgWorkCanvas.height = workH;
    if (this.meta.bgReady) {
      this.bgWorkCtx.drawImage(this.bgCanvas, 0, 0, workW, workH);
      this.bgWorkData = this.bgWorkCtx.getImageData(0, 0, workW, workH);
    } else {
      this.bgWorkData = this.bgWorkCtx.createImageData(workW, workH);
    }
  }

  beginCapture() {
    this.captureCount = 0;
    this._noiseAccum = 0;
    this._noiseSamples = 0;
    if (this.bgAcc) this.bgAcc.fill(0);
    this.meta.bgReady = false;
  }

  accumulateFrame(videoEl, layerCanvas, layerCtx, mirrored, frameMotion = 0) {
    layerCtx.save();
    layerCtx.setTransform(1, 0, 0, 1, 0, 0);
    if (mirrored) {
      layerCtx.translate(this.dispW, 0);
      layerCtx.scale(-1, 1);
    }
    layerCtx.drawImage(videoEl, 0, 0, this.dispW, this.dispH);
    layerCtx.restore();

    const pixels = layerCtx.getImageData(0, 0, this.dispW, this.dispH).data;
    for (let i = 0, j = 0; i < pixels.length; i += 4, j += 3) {
      this.bgAcc[j] += pixels[i];
      this.bgAcc[j + 1] += pixels[i + 1];
      this.bgAcc[j + 2] += pixels[i + 2];
    }

    this._noiseAccum += frameMotion * 255;
    this._noiseSamples++;
    this.captureCount++;

    if (this.captureCount >= BG_CAPTURE_FRAMES) {
      const inv = 1 / BG_CAPTURE_FRAMES;
      const out = this.bgImageData.data;
      let lumaSum = 0;
      const totalPx = out.length / 4;

      for (let i = 0, j = 0; i < out.length; i += 4, j += 3) {
        const r = this.bgAcc[j] * inv;
        const g = this.bgAcc[j + 1] * inv;
        const b = this.bgAcc[j + 2] * inv;
        out[i] = r;
        out[i + 1] = g;
        out[i + 2] = b;
        out[i + 3] = 255;
        lumaSum += 0.299 * r + 0.587 * g + 0.114 * b;
      }

      this.bgCtx.putImageData(this.bgImageData, 0, 0);
      this.bgWorkCtx.drawImage(this.bgCanvas, 0, 0, this.workW, this.workH);
      this.bgWorkData = this.bgWorkCtx.getImageData(0, 0, this.workW, this.workH);

      /* Automatically configure thresholds from room brightness and sensor noise */
      const meanLuma = lumaSum / totalPx;
      const sensorNoise = this._noiseSamples > 0 ? this._noiseAccum / this._noiseSamples : 2.5;
      const isLowLight = meanLuma < 88;
      const isHighLight = meanLuma > 165;
      const isNoisy = sensorNoise > 4.2;

      this.envConfig = {
        meanLuma,
        sensorNoise,
        fgMeanThresh: clamp(Math.round(17 + sensorNoise * 1.6), 17, 30),
        fgMaxThresh: clamp(Math.round(27 + sensorNoise * 2.0), 27, 42),
        tolerance: isLowLight || isNoisy ? 1.22 : (isHighLight ? 1.02 : 1.08),
        softness: isLowLight || isNoisy ? 3 : 2,
        grow: 2,
        shimmer: 0.16,
        profileLabel: isLowLight
          ? "Low-Light Shadow Guard"
          : (isNoisy ? "High-Gain Noise Filter" : (isHighLight ? "Bright Room Precision" : "Balanced Studio Light"))
      };

      this.meta.bgReady = true;
      this.meta.bgTime = Date.now();
      this.persistMeta();
      return { done: true, progress: 1, envConfig: this.envConfig };
    }

    return { done: false, progress: this.captureCount / BG_CAPTURE_FRAMES };
  }

  /**
   * Adapts cached background safely to room lighting or empty-area changes while INVISIBLE.
   * Crucially, pixels occluded by the person or cloak are NEVER overwritten from live video —
   * they only scale by the measured room lighting ratio so neither person nor cloth leaks into BG.
   */
  adaptSafeStep(videoEl, layerCanvas, layerCtx, mirrored, protectWorkMask, workW, workH) {
    if (!this.meta.bgReady || !this.bgImageData || !this.bgWorkData) return false;

    layerCtx.save();
    layerCtx.setTransform(1, 0, 0, 1, 0, 0);
    if (mirrored) {
      layerCtx.translate(this.dispW, 0);
      layerCtx.scale(-1, 1);
    }
    layerCtx.drawImage(videoEl, 0, 0, this.dispW, this.dispH);
    layerCtx.restore();

    const curDisp = layerCtx.getImageData(0, 0, this.dispW, this.dispH).data;
    const bgDisp = this.bgImageData.data;

    // 1. Estimate per-channel room lighting shift ratio ONLY over clear non-person pixels
    let sumCurR = 0, sumCurG = 0, sumCurB = 0;
    let sumBgR = 0, sumBgG = 0, sumBgB = 0;
    let clearDispCount = 0;
    const step = 4; // downsample display grid for fast gain estimate

    for (let dy = 0; dy < this.dispH; dy += step) {
      const wy = Math.min(workH - 1, ((dy * workH) / this.dispH) | 0);
      const wRow = wy * workW;
      const dRow = dy * this.dispW;
      for (let dx = 0; dx < this.dispW; dx += step) {
        const wx = Math.min(workW - 1, ((dx * workW) / this.dispW) | 0);
        if (protectWorkMask[wRow + wx] !== 0) continue;
        const o = (dRow + dx) * 4;
        sumCurR += curDisp[o]; sumCurG += curDisp[o + 1]; sumCurB += curDisp[o + 2];
        sumBgR += bgDisp[o]; sumBgG += bgDisp[o + 1]; sumBgB += bgDisp[o + 2];
        clearDispCount++;
      }
    }

    const totalSampled = Math.ceil(this.dispH / step) * Math.ceil(this.dispW / step);
    if (clearDispCount < totalSampled * 0.18 || clearDispCount < 80) return false;

    const reg = 12 * clearDispCount;
    const gainR = clamp((sumCurR + reg) / (sumBgR + reg), 0.55, 1.85);
    const gainG = clamp((sumCurG + reg) / (sumBgG + reg), 0.55, 1.85);
    const gainB = clamp((sumCurB + reg) / (sumBgB + reg), 0.55, 1.85);

    const alpha = 0.35;
    const scaleStepR = 1 + (gainR - 1) * alpha;
    const scaleStepG = 1 + (gainG - 1) * alpha;
    const scaleStepB = 1 + (gainB - 1) * alpha;

    // 2. Blend un-occluded background pixels toward live frame, and apply lighting scale ONLY
    //    to occluded pixels so person & cloak stay cleanly absent from cached background.
    let lumaSum = 0;
    const totalPx = this.dispW * this.dispH;
    for (let dy = 0; dy < this.dispH; dy++) {
      const wy = Math.min(workH - 1, ((dy * workH) / this.dispH) | 0);
      const wRow = wy * workW;
      const dRow = dy * this.dispW;
      for (let dx = 0; dx < this.dispW; dx++) {
        const wx = Math.min(workW - 1, ((dx * workW) / this.dispW) | 0);
        const o = (dRow + dx) * 4;
        if (protectWorkMask[wRow + wx] === 0) {
          bgDisp[o]     = clamp(Math.round(bgDisp[o]     + (curDisp[o]     - bgDisp[o])     * alpha), 0, 255);
          bgDisp[o + 1] = clamp(Math.round(bgDisp[o + 1] + (curDisp[o + 1] - bgDisp[o + 1]) * alpha), 0, 255);
          bgDisp[o + 2] = clamp(Math.round(bgDisp[o + 2] + (curDisp[o + 2] - bgDisp[o + 2]) * alpha), 0, 255);
        } else {
          bgDisp[o]     = clamp(Math.round(bgDisp[o]     * scaleStepR), 0, 255);
          bgDisp[o + 1] = clamp(Math.round(bgDisp[o + 1] * scaleStepG), 0, 255);
          bgDisp[o + 2] = clamp(Math.round(bgDisp[o + 2] * scaleStepB), 0, 255);
        }
        lumaSum += 0.299 * bgDisp[o] + 0.587 * bgDisp[o + 1] + 0.114 * bgDisp[o + 2];
      }
    }

    this.bgCtx.putImageData(this.bgImageData, 0, 0);
    this.bgWorkCtx.drawImage(this.bgCanvas, 0, 0, this.workW, this.workH);
    this.bgWorkData = this.bgWorkCtx.getImageData(0, 0, this.workW, this.workH);
    this.envConfig.meanLuma = lumaSum / totalPx;
    this.meta.bgTime = Date.now();
    return true;
  }

  persistMeta() {
    try {
      sessionStorage.setItem(SESSION_CACHE_KEY, JSON.stringify(this.meta));
    } catch (e) {}
  }

  clearAll() {
    this.captureCount = 0;
    this.meta.bgReady = false;
    this.meta.bgTime = null;
    this.meta.userReady = false;
    this.meta.userTime = null;
    this.meta.userCoveragePct = 0;
    this.meta.clothReady = false;
    this.meta.clothLabel = "";
    try { sessionStorage.removeItem(SESSION_CACHE_KEY); } catch (e) {}
  }
}

export function computeFrameMotion(workImageData, prevLuma, workW, workH) {
  const data = workImageData.data;
  const n = workW * workH;
  let diffSum = 0;
  for (let i = 0, o = 0; i < n; i++, o += 4) {
    const lum = (data[o] * 77 + data[o + 1] * 150 + data[o + 2] * 29) >> 8;
    diffSum += Math.abs(lum - prevLuma[i]);
    prevLuma[i] = lum;
  }
  return diffSum / (n * 255);
}
