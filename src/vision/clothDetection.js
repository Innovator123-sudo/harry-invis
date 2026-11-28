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
 * Returns true if the pixel is likely bare skin (not a colored cloth).
 * Key insight: skin has MODERATE saturation (0.18–0.50).
 * A bright cloth (red, blue, green, etc.) always has S > 0.55.
 * So we only exclude skin-hue pixels whose saturation is LOW (< 0.50).
 */
function isBareSkIn(hsv) {
  // Not in skin hue zone at all → safe
  if (!(hsv.h <= 28 || hsv.h >= 335)) return false;
  // Dark or desaturated → not skin
  if (hsv.v < 0.20) return false;
  // HIGH saturation → bright colored cloth (red, crimson, etc.) — do NOT exclude
  if (hsv.s >= 0.50) return false;
  // Low-to-medium saturation in skin hue zone → genuine bare skin
  return hsv.s >= 0.15;
}

export function detectNovelClothBlob(workData, fgMask, skinHairMask, userProfile, buffers, w, h) {
  const data = workData.data;
  const n = w * h;
  const { novelMask, morphA, morphB, visitedBuf, stackBuf, compBuf } = buffers;

  // Exclude only the very top strip (face/forehead) — 15% of frame
  const headZoneRows = Math.round(h * 0.15);

  for (let i = 0, o = 0; i < n; i++, o += 4) {
    if (fgMask[i] !== 255) { novelMask[i] = 0; continue; }
    // Exclude MediaPipe-detected skin/hair pixels
    if (skinHairMask && skinHairMask[i] > 135) { novelMask[i] = 0; continue; }
    // Exclude very top strip (face area)
    const row = (i / w) | 0;
    if (row < headZoneRows) { novelMask[i] = 0; continue; }
    const r = data[o], g = data[o + 1], b = data[o + 2];
    const hsv = rgbToHsv(r, g, b);
    // Exclude low-saturation skin-tone pixels (bare skin, not brightly-colored cloth)
    if (isBareSkIn(hsv)) { novelMask[i] = 0; continue; }
    novelMask[i] = userProfile.matchesUser(hsv) ? 0 : 255;
  }

  erode3(novelMask, morphA, w, h);
  dilate3(morphA, morphB, w, h);

  // Require at least 3% of work pixels — strict enough to block skin patches,
  // permissive enough to catch a cloth partially in frame
  const minPixels = Math.max(60, Math.round(n * 0.03));
  const blob = findLargestBlob(morphB, w, h, minPixels, visitedBuf, stackBuf, compBuf);

  // Spatial guard: reject blob whose centroid is in the very top 30% of frame only.
  // (A large cloth covering the full frame passes; it has centroid near center.)
  if (blob.count > 0 && blob.indices) {
    let sumRow = 0;
    const step = Math.max(1, Math.floor(blob.indices.length / 120));
    let samples = 0;
    for (let k = 0; k < blob.indices.length; k += step) {
      sumRow += (blob.indices[k] / w) | 0;
      samples++;
    }
    const centroidFrac = (sumRow / samples) / h;
    // Only reject if the blob is entirely at the very top (face/head only)
    if (centroidFrac < 0.30) {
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

export function buildClothMask(workData, clothProfile, fgMask, skinHairMask, binaryMask, w, h, tolerance, userProfile = null, buffers = null) {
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
      // --- Gate 1: must be a foreground pixel (changed from background) ---
      if (fgMask[i] !== 255) { binaryMask[i] = 0; continue; }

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

      if (!(hsvMatch || yccMatch)) { binaryMask[i] = 0; continue; }

      // --- Gate 2: MediaPipe says this is bare skin → exclude UNLESS the cloth
      //     is tightly matched (the cloth must physically be covering the skin).
      //     "Tight" = hue within half tolerance AND saturation well above skin range.
      if (skinHairMask && skinHairMask[i] > 128) {
        const clothCovering = hd <= ht * 0.55 && hsv.s >= sMin * 1.4;
        if (!clothCovering) { binaryMask[i] = 0; continue; }
      }

      // --- Gate 3: Pure-color skin discriminator (works even without MediaPipe skin mask).
      //     In the red/orange hue zone (H≤32° or H≥328°), cloth and skin share the same hue.
      //     Key distinction: red cloth has very low green channel (G/R < 0.38),
      //     while skin always has G/R > 0.44 regardless of lighting or tone.
      if (clothProfile.h <= 32 || clothProfile.h >= 328) {
        const gToR = r > 10 ? g / r : 1.0;
        if (gToR > 0.42) { binaryMask[i] = 0; continue; }
      }

      binaryMask[i] = 255;
      hits++;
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

  // --- Pass 2: Absorb secondary colors / patterns on the cloth (e.g. yellowish-pink flowers) ---
  // Any foreground pixel directly bordering the core cloth mask that does NOT belong to
  // the user's scanned body/clothes (userProfile) and is NOT bare skin is part of the cloth.
  // IMPORTANT: only absorb pixels that are SOLIDLY in the foreground (fgMask=255 AND near
  //            an already-confirmed cloth pixel) — never reach into true background.
  if (hits > 0 && buffers && buffers.morphA && buffers.morphB && userProfile && userProfile.ready) {
    const { morphA, morphB } = buffers;
    for (let step = 0; step < 2; step++) {
      // Dilate binaryMask by 1px only (was 3px) — prevents leaking into background
      dilate3(binaryMask, morphA, w, h);

      let added = 0;
      for (let i = 0, o = 0; i < n; i++, o += 4) {
        if (binaryMask[i] === 255 || morphA[i] !== 255) continue;
        if (fgMask[i] !== 255) continue;
        if (skinHairMask && skinHairMask[i] > 128) continue;

        const r = data[o], g = data[o + 1], b = data[o + 2];
        const hsv = rgbToHsv(r, g, b);
        if (isBareSkIn(hsv)) continue;
        if (userProfile.matchesUser(hsv)) continue;

        binaryMask[i] = 255;
        hits++;
        added++;
      }
      if (added === 0) break;
    }
  }

  return (hits * 100) / n;
}

export function refineClothMask(buffers, w, h, grow, softness) {
  const n = w * h;
  const { binaryMask, morphA, morphB, maskSoft, maskPrev, finalAlpha, blurTmpF, maskPixels, visitedBuf, stackBuf, compBuf } = buffers;

  // Close small gaps/patterns first so multi-color flowers on the cloth seal cleanly
  dilate3(binaryMask, morphA, w, h);
  fillSmallHoles(morphA, w, h, Math.max(20, Math.round(n * 0.08)), visitedBuf, stackBuf, compBuf);
  erode3(morphA, morphB, w, h);
  erode3(morphB, morphA, w, h);
  let src = morphA, dst = morphB;
  removeSmallComponents(src, w, h, Math.max(8, Math.round(n * 0.002)), visitedBuf, stackBuf, compBuf);
  fillSmallHoles(src, w, h, Math.max(20, Math.round(n * 0.06)), visitedBuf, stackBuf, compBuf);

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
