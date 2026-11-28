/**
 * Foreground background-subtraction, novel cloth-in-hand detection,
 * environment-adaptive cloth tuning, dual HSV + YCbCr cloth keying,
 * and morphological mask refinement.
 */
import { clamp, hueDist, rgbToHsv, rgbToYCbCr } from "./colorCalibration.js";

export function computeForegroundMask(workData, bgWorkData, fgMaskOut, workW, workH, meanThresh = 20, maxThresh = 30) {
  const cur = workData.data;
  const bg = bgWorkData.data;
  const n = workW * workH;
  let hits = 0;

  for (let i = 0, o = 0; i < n; i++, o += 4) {
    const dr = Math.abs(cur[o] - bg[o]);
    const dg = Math.abs(cur[o + 1] - bg[o + 1]);
    const db = Math.abs(cur[o + 2] - bg[o + 2]);
    const meanD = (dr + dg + db) * 0.3333;
    const maxD = dr > dg ? (dr > db ? dr : db) : (dg > db ? dg : db);
    if (meanD > meanThresh || maxD > maxThresh) {
      fgMaskOut[i] = 255;
      hits++;
    } else {
      fgMaskOut[i] = 0;
    }
  }
  return hits / n;
}

export function erode3(src, dst, w, h) {
  dst.fill(0);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = row + x;
      if (src[i] && src[i - 1] && src[i + 1] && src[i - w] && src[i + w] &&
          src[i - w - 1] && src[i - w + 1] && src[i + w - 1] && src[i + w + 1]) {
        dst[i] = 255;
      }
    }
  }
}

export function dilate3(src, dst, w, h) {
  dst.fill(0);
  for (let y = 1; y < h - 1; y++) {
    const row = y * w;
    for (let x = 1; x < w - 1; x++) {
      const i = row + x;
      if (src[i] || src[i - 1] || src[i + 1] || src[i - w] || src[i + w] ||
          src[i - w - 1] || src[i - w + 1] || src[i + w - 1] || src[i + w + 1]) {
        dst[i] = 255;
      }
    }
  }
}

export function removeSmallComponents(src, w, h, minCount, visitedBuf, stackBuf, compBuf) {
  const n = w * h;
  visitedBuf.fill(0);
  for (let seed = 0; seed < n; seed++) {
    if (src[seed] !== 255 || visitedBuf[seed]) continue;
    let sp = 0, count = 0;
    stackBuf[sp++] = seed;
    visitedBuf[seed] = 1;
    while (sp > 0) {
      const i = stackBuf[--sp];
      compBuf[count++] = i;
      const x = i % w;
      if (x > 0 && src[i - 1] === 255 && !visitedBuf[i - 1]) { visitedBuf[i - 1] = 1; stackBuf[sp++] = i - 1; }
      if (x < w - 1 && src[i + 1] === 255 && !visitedBuf[i + 1]) { visitedBuf[i + 1] = 1; stackBuf[sp++] = i + 1; }
      if (i >= w && src[i - w] === 255 && !visitedBuf[i - w]) { visitedBuf[i - w] = 1; stackBuf[sp++] = i - w; }
      if (i < n - w && src[i + w] === 255 && !visitedBuf[i + w]) { visitedBuf[i + w] = 1; stackBuf[sp++] = i + w; }
    }
    if (count < minCount) {
      for (let k = 0; k < count; k++) src[compBuf[k]] = 0;
    }
  }
}

export function fillSmallHoles(src, w, h, maxCount, visitedBuf, stackBuf, compBuf) {
  const n = w * h;
  visitedBuf.fill(0);
  for (let seed = 0; seed < n; seed++) {
    if (src[seed] !== 0 || visitedBuf[seed]) continue;
    let sp = 0, count = 0, border = false;
    stackBuf[sp++] = seed;
    visitedBuf[seed] = 1;
    while (sp > 0) {
      const i = stackBuf[--sp];
      compBuf[count++] = i;
      const x = i % w, y = (i / w) | 0;
      if (x === 0 || y === 0 || x === w - 1 || y === h - 1) border = true;
      if (x > 0 && src[i - 1] === 0 && !visitedBuf[i - 1]) { visitedBuf[i - 1] = 1; stackBuf[sp++] = i - 1; }
      if (x < w - 1 && src[i + 1] === 0 && !visitedBuf[i + 1]) { visitedBuf[i + 1] = 1; stackBuf[sp++] = i + 1; }
      if (i >= w && src[i - w] === 0 && !visitedBuf[i - w]) { visitedBuf[i - w] = 1; stackBuf[sp++] = i - w; }
      if (i < n - w && src[i + w] === 0 && !visitedBuf[i + w]) { visitedBuf[i + w] = 1; stackBuf[sp++] = i + w; }
    }
    if (!border && count <= maxCount) {
      for (let k = 0; k < count; k++) src[compBuf[k]] = 255;
    }
  }
}

export function boxBlur(src, dst, tmp, w, h, r) {
  const n = w * h;
  if (r <= 0) {
    for (let i = 0; i < n; i++) dst[i] = src[i];
    return;
  }
  const inv = 1 / (r + r + 1);
  for (let y = 0; y < h; y++) {
    const base = y * w;
    let sum = 0;
    for (let k = -r; k <= r; k++) sum += src[base + clamp(k, 0, w - 1)];
    for (let x = 0; x < w; x++) {
      tmp[base + x] = sum * inv;
      sum += src[base + clamp(x + r + 1, 0, w - 1)] - src[base + clamp(x - r, 0, w - 1)];
    }
  }
  for (let x = 0; x < w; x++) {
    let sum = 0;
    for (let k = -r; k <= r; k++) sum += tmp[clamp(k, 0, h - 1) * w + x];
    for (let y = 0; y < h; y++) {
      dst[y * w + x] = sum * inv;
      sum += tmp[clamp(y + r + 1, 0, h - 1) * w + x] - tmp[clamp(y - r, 0, h - 1) * w + x];
    }
  }
}

export function findLargestBlob(mask, w, h, minPixels, visitedBuf, stackBuf, compBuf) {
  const n = w * h;
  visitedBuf.fill(0);
  let bestCount = 0;
  let bestIndices = null;

  for (let seed = 0; seed < n; seed++) {
    if (mask[seed] !== 255 || visitedBuf[seed]) continue;
    let sp = 0, count = 0;
    stackBuf[sp++] = seed;
    visitedBuf[seed] = 1;
    while (sp > 0) {
      const i = stackBuf[--sp];
      compBuf[count++] = i;
      const x = i % w;
      if (x > 0 && mask[i - 1] === 255 && !visitedBuf[i - 1]) { visitedBuf[i - 1] = 1; stackBuf[sp++] = i - 1; }
      if (x < w - 1 && mask[i + 1] === 255 && !visitedBuf[i + 1]) { visitedBuf[i + 1] = 1; stackBuf[sp++] = i + 1; }
      if (i >= w && mask[i - w] === 255 && !visitedBuf[i - w]) { visitedBuf[i - w] = 1; stackBuf[sp++] = i - w; }
      if (i < n - w && mask[i + w] === 255 && !visitedBuf[i + w]) { visitedBuf[i + w] = 1; stackBuf[sp++] = i + w; }
    }
    if (count >= minPixels && count > bestCount) {
      bestCount = count;
      bestIndices = compBuf.slice(0, count);
    }
  }
  return { count: bestCount, indices: bestIndices };
}

/**
 * Returns true if the HSV pixel falls in the skin hue range.
 * Skin: hues 0-32° and 330-360°, with enough saturation & brightness.
 */
function isSkinHue(hsv) {
  if (hsv.s < 0.18 || hsv.v < 0.22) return false;
  return hsv.h <= 32 || hsv.h >= 330;
}

export function detectNovelClothBlob(workData, fgMask, skinHairMask, userProfile, buffers, w, h) {
  const data = workData.data;
  const n = w * h;
  const { novelMask, morphA, morphB, visitedBuf, stackBuf, compBuf } = buffers;

  // HEAD-ZONE exclusion: top 25% of frame
  const headZoneRows = Math.round(h * 0.25);

  for (let i = 0, o = 0; i < n; i++, o += 4) {
    // Exclude background pixels
    if (fgMask[i] !== 255) { novelMask[i] = 0; continue; }
    // Exclude MediaPipe-detected skin/hair
    if (skinHairMask && skinHairMask[i] > 135) { novelMask[i] = 0; continue; }
    // Exclude head zone (top 25%) — cloak is held in hands, not on the head during detection
    const row = (i / w) | 0;
    if (row < headZoneRows) { novelMask[i] = 0; continue; }
    const r = data[o], g = data[o + 1], b = data[o + 2];
    const hsv = rgbToHsv(r, g, b);
    // Exclude skin hue range — never key on bare skin
    if (isSkinHue(hsv)) { novelMask[i] = 0; continue; }
    novelMask[i] = userProfile.matchesUser(hsv) ? 0 : 255;
  }

  erode3(novelMask, morphA, w, h);
  dilate3(morphA, morphB, w, h);

  // Fix 2: raise minimum blob area — require at least 4% of work pixels
  const minPixels = Math.max(80, Math.round(n * 0.04));
  const blob = findLargestBlob(morphB, w, h, minPixels, visitedBuf, stackBuf, compBuf);

  // Fix 1 (spatial): reject blob if its centroid is in the top 40% of frame
  // (a held cloak must appear in the lower 60% of the frame at detection time)
  if (blob.count > 0 && blob.indices) {
    let sumRow = 0;
    const step = Math.max(1, Math.floor(blob.indices.length / 120));
    let samples = 0;
    for (let k = 0; k < blob.indices.length; k += step) {
      sumRow += (blob.indices[k] / w) | 0;
      samples++;
    }
    const centroidRow = sumRow / samples;
    const centroidFrac = centroidRow / h;
    // Reject if centroid is in top 40% — user just standing there, not holding cloth
    if (centroidFrac < 0.40) {
      return { count: 0, indices: null };
    }
    // Reject if blob spans > 70% frame width uniformly (more likely a torso/background, not a held object)
    let minCol = w, maxCol = 0;
    for (let k = 0; k < blob.indices.length; k += step) {
      const col = blob.indices[k] % w;
      if (col < minCol) minCol = col;
      if (col > maxCol) maxCol = col;
    }
    const colSpanFrac = (maxCol - minCol) / w;
    if (colSpanFrac > 0.72) {
      return { count: 0, indices: null };
    }
  }

  return blob;
}

/**
 * Auto-tunes cloth tolerance based on how distinct the detected cloth
 * chrominance is from the cached room background behind it.
 */
export function autoTuneClothTolerance(clothProfile, bgWorkData, indices, baseTolerance) {
  if (!clothProfile || !bgWorkData || !indices || !indices.length) return baseTolerance;
  const bg = bgWorkData.data;
  let minDistSum = 0;
  const step = Math.max(1, Math.floor(indices.length / 80));
  let samples = 0;
  for (let k = 0; k < indices.length; k += step) {
    const o = indices[k] * 4;
    const bgYcc = rgbToYCbCr(bg[o], bg[o + 1], bg[o + 2]);
    minDistSum += Math.hypot(bgYcc.cb - clothProfile.cb, bgYcc.cr - clothProfile.cr);
    samples++;
  }
  const avgSep = samples > 0 ? minDistSum / samples : 30;
  /* High separation: allow some extra tolerance for shadows, but cap at 1.18 to avoid over-matching skin */
  if (avgSep > 38) return clamp(baseTolerance + 0.15, 0.9, 1.18);
  if (avgSep < 18) return clamp(baseTolerance - 0.12, 0.82, 1.08);
  return clamp(baseTolerance, 0.82, 1.18);
}

export function buildClothMask(workData, clothProfile, fgMask, skinHairMask, binaryMask, w, h, tolerance) {
  if (!clothProfile) {
    binaryMask.fill(0);
    return 0;
  }
  const data = workData.data;
  const n = w * h;
  let hits = 0;

  if (clothProfile.mode === "CHROMA") {
    const ht = clothProfile.hTol * tolerance;
    const sMin = clamp(clothProfile.sMin / Math.sqrt(tolerance), 0.12, 0.65);
    const vMin = clothProfile.vMin;
    const cbCrTol = clothProfile.cbCrTol * tolerance;

    for (let i = 0, o = 0; i < n; i++, o += 4) {
      const r = data[o], g = data[o + 1], b = data[o + 2];
      const hsv = rgbToHsv(r, g, b);
      const hd = hueDist(hsv.h, clothProfile.h);
      const hsvMatch = hd <= ht && hsv.s >= sMin && hsv.v >= vMin;

      let yccMatch = false;
      if (!hsvMatch && hsv.v >= 0.07) {
        const ycc = rgbToYCbCr(r, g, b);
        const cDist = Math.hypot(ycc.cb - clothProfile.cb, ycc.cr - clothProfile.cr);
        if (cDist <= cbCrTol && hsv.s >= sMin * 0.7) yccMatch = true;
      }

      if (hsvMatch || yccMatch) {
        binaryMask[i] = 255;
        hits++;
      } else {
        binaryMask[i] = 0;
      }
    }
  } else {
    const cbCrTol = clothProfile.cbCrTol * tolerance;
    const yTol = clothProfile.yTol * tolerance;
    for (let i = 0, o = 0; i < n; i++, o += 4) {
      if (fgMask[i] !== 255 || (skinHairMask && skinHairMask[i] > 140)) {
        binaryMask[i] = 0;
        continue;
      }
      const ycc = rgbToYCbCr(data[o], data[o + 1], data[o + 2]);
      const cDist = Math.hypot(ycc.cb - clothProfile.cb, ycc.cr - clothProfile.cr);
      const yDist = Math.abs(ycc.y - clothProfile.y);
      if (cDist <= cbCrTol && yDist <= yTol) {
        binaryMask[i] = 255;
        hits++;
      } else {
        binaryMask[i] = 0;
      }
    }
  }
  return (hits * 100) / n;
}

export function refineClothMask(buffers, w, h, grow, softness) {
  const n = w * h;
  const { binaryMask, morphA, morphB, maskSoft, maskPrev, finalAlpha, blurTmpF, maskPixels, visitedBuf, stackBuf, compBuf } = buffers;

  erode3(binaryMask, morphA, w, h);
  let src = morphA, dst = morphB;
  removeSmallComponents(src, w, h, Math.max(8, Math.round(n * 0.0015)), visitedBuf, stackBuf, compBuf);
  fillSmallHoles(src, w, h, Math.max(20, Math.round(n * 0.035)), visitedBuf, stackBuf, compBuf);

  const passes = 1 + grow;
  for (let p = 0; p < passes; p++) {
    dilate3(src, dst, w, h);
    const t = src; src = dst; dst = t;
  }
  boxBlur(src, maskSoft, blurTmpF, w, h, softness);

  for (let i = 0, o = 0; i < n; i++, o += 4) {
    const curr = maskSoft[i];
    const prev = maskPrev[i];
    const alpha = curr >= prev ? (0.82 * curr + 0.18 * prev) : (0.55 * curr + 0.45 * prev);
    const v = alpha | 0;
    maskPrev[i] = v;
    finalAlpha[i] = v;
    maskPixels[o] = 255;
    maskPixels[o + 1] = 255;
    maskPixels[o + 2] = 255;
    maskPixels[o + 3] = v;
  }
}
