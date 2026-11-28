
import { FilesetResolver, ImageSegmenter } from "@mediapipe/tasks-vision";
import { clamp } from "./colorCalibration.js";

export const SEGMENTATION_MODELS = {
  landscape: {
    key: "landscape",
    label: "Selfie Landscape (Fast)",
    path: "./models/selfie_segmenter_landscape.tflite"
  },
  multiclass: {
    key: "multiclass",
    label: "Selfie Multiclass (Detailed)",
    path: "./models/selfie_multiclass_256x256.tflite"
  }
};

export const ML_INPUT_SIZE = 256;

export class PersonSegmentationEngine {
  constructor() {
    this.fileset = null;
    this.segmenter = null;
    this.modelKey = "landscape";
    this.delegate = "GPU";
    this.ready = false;
    this.loading = false;
    this.failed = false;
    this.errorMsg = "";
    this.labels = [];
    this.bgMaskIndex = -1;
    this.personMaskIndex = 0;
    this.hairMaskIndex = -1;
    this.faceMaskIndex = -1;
    this.bodySkinMaskIndex = -1;
    this.clothesMaskIndex = -1;
    this.mlCanvas = document.createElement("canvas");
    this.mlCanvas.width = ML_INPUT_SIZE;
    this.mlCanvas.height = ML_INPUT_SIZE;
    this.mlCtx = this.mlCanvas.getContext("2d", { willReadFrequently: true });
    this.timestampMs = 0;
    this.lastDurationMs = 0;
    this.personCoverage = 0;
    this.skinCoverage = 0;
  }

  async init(modelKey = "landscape", onStatus = null) {
    if (this.loading) return false;
    this.loading = true;
    this.ready = false;
    this.failed = false;
    this.errorMsg = "";
    this.modelKey = SEGMENTATION_MODELS[modelKey] ? modelKey : "landscape";
    const modelCfg = SEGMENTATION_MODELS[this.modelKey];

    try {
      if (this.segmenter) {
        try { this.segmenter.close(); } catch (e) {}
        this.segmenter = null;
      }

      if (onStatus) onStatus(`Loading local WASM vision runtime…`);
      if (!this.fileset) {
        this.fileset = await FilesetResolver.forVisionTasks("./wasm");
      }

      let lastErr = null;
      for (const delegate of ["GPU", "CPU"]) {
        try {
          if (onStatus) onStatus(`Initializing ${modelCfg.label} (${delegate})…`);
          this.segmenter = await ImageSegmenter.createFromOptions(this.fileset, {
            baseOptions: { modelAssetPath: modelCfg.path, delegate },
            runningMode: "VIDEO",
            outputConfidenceMasks: true,
            outputCategoryMask: false
          });
          this.delegate = delegate;
          this._resolveLabels();
          this.ready = true;
          this.loading = false;
          if (onStatus) onStatus(`Vision ready (${modelCfg.label}, ${delegate})`);
          return true;
        } catch (err) {
          lastErr = err;
          console.warn(`[Veilcast] ${modelKey}/${delegate} failed:`, err);
        }
      }
      throw lastErr || new Error("Could not initialize ImageSegmenter");
    } catch (err) {
      this.failed = true;
      this.loading = false;
      this.ready = false;
      this.errorMsg = err && err.message ? err.message : "Vision unavailable";
      if (onStatus) onStatus(`Vision fallback: ${this.errorMsg}`);
      return false;
    }
  }

  _resolveLabels() {
    let labels = [];
    try {
      if (this.segmenter && typeof this.segmenter.getLabels === "function") {
        labels = this.segmenter.getLabels() || [];
      }
    } catch (e) {}
    this.labels = labels;

    const lower = labels.map(l => String(l).toLowerCase());
    this.bgMaskIndex = lower.findIndex(l => l.includes("background"));
    this.hairMaskIndex = lower.findIndex(l => l.includes("hair"));
    // face-skin label (index 3 in multiclass: "face-skin" or "face")
    this.faceMaskIndex = lower.findIndex(l => l.includes("face"));
    // body-skin label (index 2 in multiclass: "body-skin")
    this.bodySkinMaskIndex = lower.findIndex(l => l.includes("body") && l.includes("skin"));
    this.clothesMaskIndex = lower.findIndex(l => l.includes("cloth"));

    const explicitPerson = lower.findIndex(l => l.includes("person") || l.includes("selfie") || l.includes("foreground"));
    if (explicitPerson >= 0) {
      this.personMaskIndex = explicitPerson;
    } else if (this.bgMaskIndex >= 0) {
      this.personMaskIndex = -1; /* derive person = 1 - background */
    } else {
      this.personMaskIndex = 0;
    }
  }

  segment(videoEl, now, workW, workH, mirrored, personMaskOut, skinHairMaskOut, clothesMaskOut) {
    if (!this.ready || !this.segmenter) return false;
    const t0 = performance.now();

    // Letterbox-fit into ML_INPUT_SIZE x ML_INPUT_SIZE so 9:16 portrait mobile feeds
    // aren't squashed 1.78x into 1:1 (which distorts room geometry into fake people).
    const vw = videoEl.videoWidth || ML_INPUT_SIZE;
    const vh = videoEl.videoHeight || ML_INPUT_SIZE;
    const fitScale = Math.min(ML_INPUT_SIZE / vw, ML_INPUT_SIZE / vh);
    const drawW = vw * fitScale;
    const drawH = vh * fitScale;
    const padX = (ML_INPUT_SIZE - drawW) * 0.5;
    const padY = (ML_INPUT_SIZE - drawH) * 0.5;

    this.mlCtx.save();
    this.mlCtx.setTransform(1, 0, 0, 1, 0, 0);
    this.mlCtx.fillStyle = "#000";
    this.mlCtx.fillRect(0, 0, ML_INPUT_SIZE, ML_INPUT_SIZE);
    this.mlCtx.drawImage(videoEl, padX, padY, drawW, drawH);
    this.mlCtx.restore();

    this.timestampMs = Math.max(this.timestampMs + 1, Math.round(now));

    try {
      const result = this.segmenter.segmentForVideo(this.mlCanvas, this.timestampMs);
      const masks = result && result.confidenceMasks;
      if (!masks || !masks.length) return false;

      let primaryArr = null;
      let invertPrimary = false;
      if (this.personMaskIndex >= 0 && masks[this.personMaskIndex]) {
        primaryArr = masks[this.personMaskIndex].getAsFloat32Array();
        invertPrimary = false;
      } else if (this.bgMaskIndex >= 0 && masks[this.bgMaskIndex]) {
        primaryArr = masks[this.bgMaskIndex].getAsFloat32Array();
        invertPrimary = true; // background confidence inverted = person
      } else if (masks.length >= 2) {
        primaryArr = masks[0].getAsFloat32Array();
        invertPrimary = true;
      } else {
        primaryArr = masks[0].getAsFloat32Array();
        invertPrimary = false;
      }
      // Landscape model is noisier than multiclass (1-class vs 6-class), so require higher confidence
      const personThresh = (this.modelKey === "landscape" || invertPrimary) ? 198 : 155;

      const hairArr = this.hairMaskIndex >= 0 && masks[this.hairMaskIndex] ? masks[this.hairMaskIndex].getAsFloat32Array() : null;
      const faceArr = this.faceMaskIndex >= 0 && masks[this.faceMaskIndex] ? masks[this.faceMaskIndex].getAsFloat32Array() : null;
      const bodySkinArr = this.bodySkinMaskIndex >= 0 && masks[this.bodySkinMaskIndex] ? masks[this.bodySkinMaskIndex].getAsFloat32Array() : null;
      const clothesArr = this.clothesMaskIndex >= 0 && masks[this.clothesMaskIndex] ? masks[this.clothesMaskIndex].getAsFloat32Array() : null;

      const mw = ML_INPUT_SIZE, mh = ML_INPUT_SIZE;
      let pHits = 0;
      let sHits = 0;

      for (let y = 0; y < workH; y++) {
        const sy = padY + ((y + 0.5) / workH) * drawH - 0.5;
        const y0 = clamp(Math.floor(sy), 0, mh - 1);
        const y1 = Math.min(y0 + 1, mh - 1);
        const fy = clamp(sy - y0, 0, 1);
        const r0 = y0 * mw, r1 = y1 * mw, row = y * workW;

        for (let x = 0; x < workW; x++) {
          const nx = mirrored ? 1 - (x + 0.5) / workW : (x + 0.5) / workW;
          const sx = padX + nx * drawW - 0.5;
          const x0 = clamp(Math.floor(sx), 0, mw - 1);
          const x1 = Math.min(x0 + 1, mw - 1);
          const fx = clamp(sx - x0, 0, 1);

          const i00 = r0 + x0, i10 = r0 + x1, i01 = r1 + x0, i11 = r1 + x1;
          const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;

          const pRaw = primaryArr[i00] * w00 + primaryArr[i10] * w10 + primaryArr[i01] * w01 + primaryArr[i11] * w11;
          const pProb = invertPrimary ? 1 - pRaw : pRaw;
          const pv = clamp(Math.round(pProb * 255), 0, 255);
          personMaskOut[row + x] = pv;
          if (pv > personThresh) pHits++;

          if (skinHairMaskOut) {
            if (hairArr || faceArr || bodySkinArr) {
              const hp = hairArr ? (hairArr[i00] * w00 + hairArr[i10] * w10 + hairArr[i01] * w01 + hairArr[i11] * w11) : 0;
              const fp = faceArr ? (faceArr[i00] * w00 + faceArr[i10] * w10 + faceArr[i01] * w01 + faceArr[i11] * w11) : 0;
              const bp = bodySkinArr ? (bodySkinArr[i00] * w00 + bodySkinArr[i10] * w10 + bodySkinArr[i01] * w01 + bodySkinArr[i11] * w11) : 0;
              const sv = clamp(Math.round(Math.max(hp, fp, bp) * 255), 0, 255);
              skinHairMaskOut[row + x] = sv;
              if (sv > 128) sHits++;
            } else {
              skinHairMaskOut[row + x] = 0;
            }
          }

          if (clothesMaskOut) {
            if (clothesArr) {
              const cp = clothesArr[i00] * w00 + clothesArr[i10] * w10 + clothesArr[i01] * w01 + clothesArr[i11] * w11;
              clothesMaskOut[row + x] = clamp(Math.round(cp * 255), 0, 255);
            } else {
              clothesMaskOut[row + x] = 0;
            }
          }
        }
      }

      const total = workW * workH;
      this.personCoverage = pHits / total;
      this.skinCoverage = sHits / total;
      return true;
    } catch (err) {
      return false;
    } finally {
      this.lastDurationMs = performance.now() - t0;
    }
  }

  dispose() {
    if (this.segmenter) {
      try { this.segmenter.close(); } catch (e) {}
      this.segmenter = null;
    }
    this.ready = false;
  }
}
