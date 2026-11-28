/**
 * HSV / YCbCr color space utilities, cloth preset definitions,
 * user body & clothing histogram profiling, and tap-to-sample calibration.
 */

export const H_BINS = 24;
export const S_BINS = 8;
export const V_BINS = 4;
export const CHROMA_BINS = H_BINS * S_BINS * V_BINS;
export const GRAY_BINS = 16;

export const CLOTH_PRESETS = {
  auto:    { key: "auto",    name: "Auto-Detect Novel Cloth", swatch: null },
  emerald: { key: "emerald", name: "Emerald Green", swatch: "#1fa86a", h: 142, hTol: 26, sMin: 0.28, vMin: 0.14, cb: 102, cr: 92, cbCrTol: 26 },
  royal:   { key: "royal",   name: "Royal Blue",    swatch: "#2f5bea", h: 222, hTol: 26, sMin: 0.28, vMin: 0.14, cb: 174, cr: 108, cbCrTol: 26 },
  crimson: { key: "crimson", name: "Crimson Red",   swatch: "#d43340", h: 356, hTol: 22, sMin: 0.34, vMin: 0.16, cb: 108, cr: 178, cbCrTol: 26 },
  violet:  { key: "violet",  name: "Deep Violet",   swatch: "#7c5ce6", h: 262, hTol: 26, sMin: 0.26, vMin: 0.14, cb: 162, cr: 142, cbCrTol: 26 }
};

export function clamp(v, a, b) {
  return v < a ? a : (v > b ? b : v);
}

export function rgbToHsv(r, g, b) {
  const max = r > g ? (r > b ? r : b) : (g > b ? g : b);
  const min = r < g ? (r < b ? r : b) : (g < b ? g : b);
  const d = max - min;
  let h = 0;
  if (d > 0) {
    if (max === r) h = 60 * (((g - b) / d) % 6);
    else if (max === g) h = 60 * (((b - r) / d) + 2);
    else h = 60 * (((r - g) / d) + 4);
    if (h < 0) h += 360;
  }
  return { h, s: max === 0 ? 0 : d / max, v: max / 255 };
}

export function rgbToYCbCr(r, g, b) {
  return {
    y: 0.299 * r + 0.587 * g + 0.114 * b,
    cb: 128 - 0.168736 * r - 0.331264 * g + 0.5 * b,
    cr: 128 + 0.5 * r - 0.418688 * g - 0.081312 * b
  };
}

export function rgbToHex(r, g, b) {
  return "#" + [r, g, b].map(x => clamp(Math.round(x), 0, 255).toString(16).padStart(2, "0")).join("");
}

export function hueDist(a, b) {
  const d = Math.abs(a - b);
  return d > 180 ? 360 - d : d;
}

export function hsvToBin(h, s, v) {
  if (s < 0.16) {
    return -1 - clamp(Math.floor(v * GRAY_BINS), 0, GRAY_BINS - 1);
  }
  const hb = clamp(Math.floor((h / 360) * H_BINS), 0, H_BINS - 1);
  const sb = clamp(Math.floor(s * S_BINS), 0, S_BINS - 1);
  const vb = clamp(Math.floor(v * V_BINS), 0, V_BINS - 1);
  return (hb * S_BINS + sb) * V_BINS + vb;
}

export function presetToClothProfile(presetKey) {
  const p = CLOTH_PRESETS[presetKey];
  if (!p || presetKey === "auto") return null;
  return {
    mode: "CHROMA",
    source: presetKey,
    name: p.name,
    h: p.h,
    hTol: p.hTol,
    sMin: p.sMin,
    vMin: p.vMin,
    y: 120,
    cb: p.cb,
    cr: p.cr,
    cbCrTol: p.cbCrTol,
    yTol: 60,
    hex: p.swatch
  };
}

export function sampleRegionProfile(imageData, indices, sourceName = "sampled") {
  const data = imageData.data;
  const count = indices.length;
  if (!count) return null;

  let sumC = 0, sumS = 0, sumR = 0, sumG = 0, sumB = 0;
  let sumY = 0, sumCb = 0, sumCr = 0;
  let chromaCount = 0;
  const sArr = [], vArr = [], cbArr = [], crArr = [], rgbChromaArr = [];

  for (let k = 0; k < count; k++) {
    const o = indices[k] * 4;
    const r = data[o], g = data[o + 1], b = data[o + 2];
    sumR += r; sumG += g; sumB += b;
    const maxC = r > g ? (r > b ? r : b) : (g > b ? g : b);
    const minC = r < g ? (r < b ? r : b) : (g < b ? g : b);
    rgbChromaArr.push(maxC - minC);
    const hsv = rgbToHsv(r, g, b);
    const ycc = rgbToYCbCr(r, g, b);
    sumY += ycc.y; sumCb += ycc.cb; sumCr += ycc.cr;
    cbArr.push(ycc.cb); crArr.push(ycc.cr);
    sArr.push(hsv.s); vArr.push(hsv.v);

    if (hsv.s >= 0.16) {
      const rad = hsv.h * Math.PI / 180;
      sumC += Math.cos(rad);
      sumS += Math.sin(rad);
      chromaCount++;
    }
  }

  sArr.sort((a, b) => a - b);
  vArr.sort((a, b) => a - b);
  rgbChromaArr.sort((a, b) => a - b);
  const medS = sArr[count >> 1];
  const medV = vArr[count >> 1];
  const medRgbChroma = rgbChromaArr[count >> 1];
  const meanY = sumY / count, meanCb = sumCb / count, meanCr = sumCr / count;

  let cbCrSum = 0;
  for (let k = 0; k < count; k++) {
    cbCrSum += Math.hypot(cbArr[k] - meanCb, crArr[k] - meanCr);
  }
  const meanCbCrDist = cbCrSum / count;
  const avgR = sumR / count, avgG = sumG / count, avgB = sumB / count;
  const hex = rgbToHex(avgR, avgG, avgB);

  if (medS >= 0.20 && chromaCount > count * 0.45) {
    const R = Math.min(1, Math.hypot(sumC, sumS) / chromaCount);
    let meanH = Math.atan2(sumS, sumC) * 180 / Math.PI;
    if (meanH < 0) meanH += 360;
    const stdDeg = (R >= 1 ? 0 : (R <= 0 ? Math.PI : Math.sqrt(-2 * Math.log(R)))) * 180 / Math.PI;

    return {
      mode: "CHROMA",
      source: sourceName,
      name: `Hue ${Math.round(meanH)}°`,
      h: meanH,
      hTol: clamp(stdDeg * 1.85 + 10, 14, 28),
      sMin: clamp(medS * 0.54, 0.20, 0.56),
      vMin: clamp(medV * 0.40, 0.14, 0.34),
      chromaMin: clamp(Math.round(medRgbChroma * 0.32), 18, 48),
      medS,
      medV,
      medRgbChroma,
      y: meanY,
      cb: meanCb,
      cr: meanCr,
      cbCrTol: clamp(meanCbCrDist * 2.0 + 10, 14, 28),
      yTol: 52,
      hex
    };
  }

  return {
    mode: "NEUTRAL",
    source: sourceName,
    name: "Neutral Cloth",
    h: 0, hTol: 360, sMin: 0, vMin: 0,
    medS,
    medV,
    y: meanY,
    cb: meanCb,
    cr: meanCr,
    cbCrTol: clamp(meanCbCrDist * 2.0 + 12, 14, 28),
    yTol: 48,
    hex
  };
}

export class UserAppearanceProfile {
  constructor() {
    this.chromaHist = new Float32Array(CHROMA_BINS);
    this.grayHist = new Float32Array(GRAY_BINS);
    this.samples = 0;
    this.ready = false;
  }

  reset() {
    this.chromaHist.fill(0);
    this.grayHist.fill(0);
    this.samples = 0;
    this.ready = false;
  }

  accumulate(imageData, personMask, fgMask, useMlMask) {
    const data = imageData.data;
    const n = personMask.length;
    let hits = 0;

    for (let i = 0, o = 0; i < n; i++, o += 4) {
      // Strictly sample the ML-detected person when ML is active so room/exposure shifts
      // outside the person never contaminate the user appearance profile.
      const isUser = useMlMask ? (personMask[i] > 115) : (fgMask[i] === 255);
      if (!isUser) continue;
      hits++;
      const hsv = rgbToHsv(data[o], data[o + 1], data[o + 2]);
      const bin = hsvToBin(hsv.h, hsv.s, hsv.v);
      if (bin < 0) this.grayHist[-bin - 1] += 1;
      else this.chromaHist[bin] += 1;
      this.samples++;
    }
    return hits;
  }

  finalize() {
    if (this.samples < 40) return false;
    const inv = 1 / this.samples;
    const raw = new Float32Array(this.chromaHist);
    for (let hb = 0; hb < H_BINS; hb++) {
      for (let sb = 0; sb < S_BINS; sb++) {
        for (let vb = 0; vb < V_BINS; vb++) {
          const idx = (hb * S_BINS + sb) * V_BINS + vb;
          let acc = raw[idx] * 0.52;
          const hPrev = (hb - 1 + H_BINS) % H_BINS;
          const hNext = (hb + 1) % H_BINS;
          acc += (raw[(hPrev * S_BINS + sb) * V_BINS + vb] + raw[(hNext * S_BINS + sb) * V_BINS + vb]) * 0.12;
          if (sb > 0) acc += raw[(hb * S_BINS + (sb - 1)) * V_BINS + vb] * 0.06;
          if (sb < S_BINS - 1) acc += raw[(hb * S_BINS + (sb + 1)) * V_BINS + vb] * 0.06;
          if (vb > 0) acc += raw[(hb * S_BINS + sb) * V_BINS + (vb - 1)] * 0.06;
          if (vb < V_BINS - 1) acc += raw[(hb * S_BINS + sb) * V_BINS + (vb + 1)] * 0.06;
          this.chromaHist[idx] = acc * inv;
        }
      }
    }
    for (let g = 0; g < GRAY_BINS; g++) this.grayHist[g] *= inv;
    this.ready = true;
    return true;
  }

  matchesUser(hsv) {
    if (!this.ready) return false;
    const bin = hsvToBin(hsv.h, hsv.s, hsv.v);
    if (bin < 0) {
      const gi = -bin - 1;
      const gScore = this.grayHist[gi] +
        (gi > 0 ? this.grayHist[gi - 1] * 0.55 : 0) +
        (gi < GRAY_BINS - 1 ? this.grayHist[gi + 1] * 0.55 : 0) +
        (gi > 1 ? this.grayHist[gi - 2] * 0.25 : 0) +
        (gi < GRAY_BINS - 2 ? this.grayHist[gi + 2] * 0.25 : 0);
      return gScore > 0.010;
    }
    return this.chromaHist[bin] > 0.0018;
  }
}
