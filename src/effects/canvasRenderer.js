/**
 * Canvas management, preallocated pixel buffer pool, video framing,
 * snapshot download, and MediaRecorder video export.
 */

export const DISPLAY_LONG_SIDE_MAX = 960;

export class CanvasRenderer {
  constructor(displayCanvas) {
    this.displayCanvas = displayCanvas;
    this.displayCtx = displayCanvas.getContext("2d", { alpha: false });

    this.workCanvas = document.createElement("canvas");
    this.workCtx = this.workCanvas.getContext("2d", { willReadFrequently: true });

    this.maskCanvas = document.createElement("canvas");
    this.maskCtx = this.maskCanvas.getContext("2d");

    this.layerCanvas = document.createElement("canvas");
    this.layerCtx = this.layerCanvas.getContext("2d");

    this.glowCanvas = document.createElement("canvas");
    this.glowCtx = this.glowCanvas.getContext("2d");

    this.videoW = 0;
    this.videoH = 0;
    this.dispW = 0;
    this.dispH = 0;
    this.workW = 0;
    this.workH = 0;
    this.dpr = 1;

    this.buffers = null;
  }

  setupGeometry(videoW, videoH, procLongSide, tier) {
    this.videoW = videoW;
    this.videoH = videoH;
    const scale = Math.min(1, DISPLAY_LONG_SIDE_MAX / Math.max(videoW, videoH));
    this.dispW = Math.max(2, Math.round(videoW * scale));
    this.dispH = Math.max(2, Math.round(videoH * scale));
    this.dpr = tier < 2 ? 1 : Math.min(window.devicePixelRatio || 1, 2);

    this.displayCanvas.width = Math.round(this.dispW * this.dpr);
    this.displayCanvas.height = Math.round(this.dispH * this.dpr);
    this.displayCtx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    this.displayCtx.imageSmoothingEnabled = true;

    this.layerCanvas.width = this.dispW;
    this.layerCanvas.height = this.dispH;

    this.allocateWorkBuffers(procLongSide);
  }

  allocateWorkBuffers(procLongSide) {
    const longest = Math.max(this.videoW, this.videoH);
    this.workW = Math.max(2, Math.round((procLongSide * this.videoW) / longest));
    this.workH = Math.max(2, Math.round((procLongSide * this.videoH) / longest));
    const n = this.workW * this.workH;

    this.workCanvas.width = this.workW;
    this.workCanvas.height = this.workH;
    this.maskCanvas.width = this.workW;
    this.maskCanvas.height = this.workH;
    this.glowCanvas.width = this.workW;
    this.glowCanvas.height = this.workH;

    const maskPixels = new Uint8ClampedArray(n * 4);
    const glowPixels = new Uint8ClampedArray(n * 4);

    this.buffers = {
      workImageData: this.workCtx.createImageData(this.workW, this.workH),
      maskPixels,
      maskImageData: new ImageData(maskPixels, this.workW, this.workH),
      glowPixels,
      glowImageData: new ImageData(glowPixels, this.workW, this.workH),
      prevLuma: new Uint8Array(n),
      fgMask: new Uint8Array(n),
      novelMask: new Uint8Array(n),
      binaryMask: new Uint8Array(n),
      morphA: new Uint8Array(n),
      morphB: new Uint8Array(n),
      maskSoft: new Uint8Array(n),
      maskPrev: new Uint8Array(n),
      finalAlpha: new Uint8Array(n),
      blurTmpF: new Float32Array(n),
      personMask: new Uint8Array(n),
      skinHairMask: new Uint8Array(n),
      clothesMask: new Uint8Array(n),
      stackBuf: new Int32Array(n),
      compBuf: new Int32Array(n),
      visitedBuf: new Uint8Array(n)
    };
  }

  layoutStage(stageRegion) {
    if (!this.dispW || !this.dispH || !stageRegion) return;
    const rect = stageRegion.getBoundingClientRect();
    if (rect.width < 2 || rect.height < 2) return;
    const ar = this.dispW / this.dispH;
    let w = rect.width;
    let h = w / ar;
    if (h > rect.height) {
      h = rect.height;
      w = h * ar;
    }
    this.displayCanvas.style.width = Math.floor(w) + "px";
    this.displayCanvas.style.height = Math.floor(h) + "px";
  }

  captureWorkFrame(videoEl, mirrored) {
    this.workCtx.save();
    this.workCtx.setTransform(1, 0, 0, 1, 0, 0);
    if (mirrored) {
      this.workCtx.translate(this.workW, 0);
      this.workCtx.scale(-1, 1);
    }
    this.workCtx.drawImage(videoEl, 0, 0, this.workW, this.workH);
    this.workCtx.restore();
    this.buffers.workImageData = this.workCtx.getImageData(0, 0, this.workW, this.workH);
    return this.buffers.workImageData;
  }

  drawVideoToDisplay(videoEl, mirrored) {
    this.displayCtx.save();
    this.displayCtx.setTransform(this.dpr, 0, 0, this.dpr, 0, 0);
    if (mirrored) {
      this.displayCtx.translate(this.dispW, 0);
      this.displayCtx.scale(-1, 1);
    }
    this.displayCtx.drawImage(videoEl, 0, 0, this.dispW, this.dispH);
    this.displayCtx.restore();
  }
}

export function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 4000);
}
