
import { clamp, hueDist, rgbToHsv, rgbToYCbCr } from "./colorCalibration.js";

const _gainSamples = new Float32Array(360);


function estimateGlobalExposureGain(cur, bg, n, personMask) {
  const step = Math.max(1, (n / 340) | 0);
  let count = 0;
  for (let i = 0; i < n && count < _gainSamples.length; i += step) {
    if (personMask && personMask[i] >= 55) continue;
    const o = i * 4;
    const br = bg[o], bgc = bg[o + 1], bb = bg[o + 2];
    const cr = cur[o], cg = cur[o + 1], cb = cur[o + 2];
    const k = (cr + cg + cb + 36) / (br + bgc + bb + 36);
    if (k < 0.55 || k > 1.75) continue;
    const res = Math.abs(cr - ((br + 12) * k - 12))
              + Math.abs(cg - ((bgc + 12) * k - 12))
              + Math.abs(cb - ((bb + 12) * k - 12));
    if (res < 36) {
      _gainSamples[count++] = k;
    }
  }
  if (count < 24) return 1.0;
  const sub = _gainSamples.subarray(0, count);
  sub.sort();
  return clamp(sub[count >> 1], 0.65, 1.55);
}

export function computeForegroundMask(workData, bgWorkData, fgMaskOut, workW, workH, meanThresh = 20, maxThresh = 30, personMask = null) {
  const cur = workData.data;
  const bg = bgWorkData.data;
  const n = workW * workH;
  const gain = estimateGlobalExposureGain(cur, bg, n, personMask);
  const resMeanThresh = meanThresh * 0.72;
  const resMaxThresh = maxThresh * 0.78;
  let hits = 0;

  for (let i = 0, o = 0; i < n; i++, o += 4) {
    const cr = cur[o], cg = cur[o + 1], cb = cur[o + 2];
    const br = bg[o], bgc = bg[o + 1], bb = bg[o + 2];

    // Compare against globally exposure-compensated background
    const sr = clamp(br * gain, 0, 255);
    const sg = clamp(bgc * gain, 0, 255);
    const sb = clamp(bb * gain, 0, 255);

    const dr = Math.abs(cr - sr);
    const dg = Math.abs(cg - sg);
    const db = Math.abs(cb - sb);
    const meanD = (dr + dg + db) * 0.3333;
    const maxD = dr > dg ? (dr > db ? dr : db) : (dg > db ? dg : db);

    if (meanD <= meanThresh && maxD <= maxThresh) {
      fgMaskOut[i] = 0;
      continue;
    }

    // Per-pixel shadow / illumination invariance: reject wall shadows or local AE flicker
    // where RGB channel ratios stay identical to the background pixel.
    const k = (cr + cg + cb + 36) / (br + bgc + bb + 36);
    if (k >= 0.48 && k <= 1.72) {
      const rr = Math.abs(cr - ((br + 12) * k - 12));
      const rg = Math.abs(cg - ((bgc + 12) * k - 12));
      const rb = Math.abs(cb - ((bb + 12) * k - 12));
      const resMean = (rr + rg + rb) * 0.3333;
      const resMax = rr > rg ? (rr > rb ? rr : rb) : (rg > rb ? rg : rb);
      const lumJump = Math.abs(0.299 * (cr - sr) + 0.587 * (cg - sg) + 0.114 * (cb - sb));
      if (lumJump < 58 && resMean < resMeanThresh && resMax < resMaxThresh) {
        fgMaskOut[i] = 0;
        continue;
      }
    }

    fgMaskOut[i] = 255;
    hits++;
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
    if (skinHairMask && skinHairMask[i] > 125) { novelMask[i] = 0; continue; }
    // Exclude very top strip (face area)
    const row = (i / w) | 0;
    if (row < headZoneRows) { novelMask[i] = 0; continue; }
    const r = data[o], g = data[o + 1], b = data[o + 2];
    const hsv = rgbToHsv(r, g, b);
    // Exclude low-saturation skin-tone pixels (bare skin, not brightly-colored cloth)
    if (isBareSkIn(hsv)) { novelMask[i] = 0; continue; }
    novelMask[i] = userProfile.matchesUser(hsv) ? 0 : 255;
  }

  // 2x erode + 2x dilate opening removes thin edge halos around hair/hat/jacket
  // while keeping solid newly-held cloth intact.
  erode3(novelMask, morphA, w, h);
  erode3(morphA, morphB, w, h);
  dilate3(morphB, morphA, w, h);
  dilate3(morphA, morphB, w, h);

  // Require at least 4% of work pixels so random jacket folds or wall edges don't lock
  const minPixels = Math.max(80, Math.round(n * 0.04));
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
 * Measures average chrominance and RGB separation between candidate cloth pixels
 * and the cached room background behind them, rejecting exposure/wall false locks.
 */
export function measureBgColorSeparation(workData, bgWorkData, indices) {
  if (!bgWorkData || !indices || !indices.length) {
    return { avgCbCrDist: 999, avgRgbDist: 999, avgLumaDiff: 999 };
  }
  const cur = workData.data;
  const bg = bgWorkData.data;
  const step = Math.max(1, Math.floor(indices.length / 100));
  let cbCrSum = 0, rgbSum = 0, lumaSum = 0, samples = 0;
  for (let k = 0; k < indices.length; k += step) {
    const o = indices[k] * 4;
    const cr = cur[o], cg = cur[o + 1], cb = cur[o + 2];
    const br = bg[o], bgc = bg[o + 1], bb = bg[o + 2];
    const cYcc = rgbToYCbCr(cr, cg, cb);
    const bYcc = rgbToYCbCr(br, bgc, bb);
    cbCrSum += Math.hypot(cYcc.cb - bYcc.cb, cYcc.cr - bYcc.cr);
    rgbSum += Math.hypot(cr - br, cg - bgc, cb - bb);
    lumaSum += Math.abs(cYcc.y - bYcc.y);
    samples++;
  }
  if (!samples) return { avgCbCrDist: 999, avgRgbDist: 999, avgLumaDiff: 999 };
  return {
    avgCbCrDist: cbCrSum / samples,
    avgRgbDist: rgbSum / samples,
    avgLumaDiff: lumaSum / samples
  };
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
      if (!hsvMatch && hsv.v >= 0.09 && hd <= ht * 1.4 && hsv.s >= sMin * 0.85) {
        const ycc = rgbToYCbCr(r, g, b);
        const cDist = Math.hypot(ycc.cb - clothProfile.cb, ycc.cr - clothProfile.cr);
        const yDist = Math.abs(ycc.y - clothProfile.y);
        if (cDist <= cbCrTol && yDist <= clothProfile.yTol * tolerance) yccMatch = true;
      }

      if (!(hsvMatch || yccMatch)) { binaryMask[i] = 0; continue; }

      // Protect scanned user appearance (beanie, jacket, outfit) unless the pixel is a
      // strong core match to the locked cloak color.
      if (userProfile && userProfile.ready && userProfile.matchesUser(hsv)) {
        const strongCoreMatch = hd <= ht * 0.65 && hsv.s >= Math.max(0.32, sMin * 1.15);
        if (!strongCoreMatch) { binaryMask[i] = 0; continue; }
      }

      // --- Gate 2: MediaPipe says this is bare skin → exclude UNLESS the cloth
      //     is tightly matched (the cloth must physically be covering the skin).
      if (skinHairMask && skinHairMask[i] > 120) {
        const clothCovering = hd <= ht * 0.5 && hsv.s >= Math.max(0.40, sMin * 1.35);
        if (!clothCovering) { binaryMask[i] = 0; continue; }
      }

      // --- Gate 3: Pure-color skin discriminator (works even without MediaPipe skin mask).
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
      if (fgMask[i] !== 255 || (skinHairMask && skinHairMask[i] > 130)) {
        binaryMask[i] = 0;
        continue;
      }
      const r = data[o], g = data[o + 1], b = data[o + 2];
      const hsv = rgbToHsv(r, g, b);
      if (isBareSkIn(hsv)) { binaryMask[i] = 0; continue; }
      const ycc = rgbToYCbCr(r, g, b);
      const cDist = Math.hypot(ycc.cb - clothProfile.cb, ycc.cr - clothProfile.cr);
      const yDist = Math.abs(ycc.y - clothProfile.y);
      if (cDist <= cbCrTol && yDist <= yTol) {
        if (userProfile && userProfile.ready && userProfile.matchesUser(hsv) &&
            !(cDist <= cbCrTol * 0.65 && yDist <= yTol * 0.65)) {
          binaryMask[i] = 0;
          continue;
        }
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
  removeSmallComponents(src, w, h, Math.max(18, Math.round(n * 0.0055)), visitedBuf, stackBuf, compBuf);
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
