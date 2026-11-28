/**
 * Real-time cloak compositing and diagnostic overlay rendering.
 * Replaces pixels masked by the cloth (including covered body/head regions)
 * with the corresponding pixels from the cached background plate.
 */

export const VIEW_MODES = {
  CLOAK: "CLOAK",
  CLOTH_MASK: "CLOTH_MASK",
  PERSON_MASK: "PERSON_MASK"
};

export function renderMaskOverlay(maskDataArr, colorRgb, buffers, maskCtx, layerCanvas, layerCtx, displayCtx, dispW, dispH, workW, workH, alpha = 0.55) {
  const n = workW * workH;
  const px = buffers.maskPixels;
  for (let i = 0, o = 0; i < n; i++, o += 4) {
    px[o] = colorRgb[0];
    px[o + 1] = colorRgb[1];
    px[o + 2] = colorRgb[2];
    px[o + 3] = maskDataArr[i];
  }
  maskCtx.putImageData(buffers.maskImageData, 0, 0);
  layerCtx.clearRect(0, 0, dispW, dispH);
  layerCtx.globalCompositeOperation = "source-over";
  layerCtx.imageSmoothingEnabled = true;
  layerCtx.imageSmoothingQuality = "high";
  layerCtx.drawImage(maskCtx.canvas, 0, 0, dispW, dispH);

  displayCtx.save();
  displayCtx.globalAlpha = alpha;
  displayCtx.drawImage(layerCanvas, 0, 0);
  displayCtx.restore();
}

export function renderInvisibilityComposite({
  displayCtx,
  layerCanvas,
  layerCtx,
  maskCanvas,
  maskCtx,
  glowCanvas,
  glowCtx,
  bgCanvas,
  buffers,
  dispW,
  dispH,
  workW,
  workH,
  now,
  shimmerAmount,
  reduceMotion
}) {
  maskCtx.putImageData(buffers.maskImageData, 0, 0);
  layerCtx.clearRect(0, 0, dispW, dispH);
  layerCtx.globalCompositeOperation = "source-over";
  layerCtx.imageSmoothingEnabled = true;
  layerCtx.imageSmoothingQuality = "high";
  layerCtx.drawImage(maskCanvas, 0, 0, dispW, dispH);

  /* Keep cached background only inside the detected cloth region */
  layerCtx.globalCompositeOperation = "source-in";
  layerCtx.drawImage(bgCanvas, 0, 0);
  layerCtx.globalCompositeOperation = "source-over";

  displayCtx.drawImage(layerCanvas, 0, 0);

  if (shimmerAmount > 0 && !reduceMotion) {
    const n = workW * workH;
    const t = now * 0.0012;
    const glowPixels = buffers.glowPixels;
    const finalAlpha = buffers.finalAlpha;
    for (let i = 0, o = 0; i < n; i++, o += 4) {
      const a = finalAlpha[i] / 255;
      const edge = 4 * a * (1 - a);
      if (edge <= 0.01) { glowPixels[o + 3] = 0; continue; }
      const x = i % workW, y = (i / workW) | 0;
      const wave = 0.6 + 0.4 * Math.sin(x * 0.05 + y * 0.04 + t * 2);
      glowPixels[o] = 212;
      glowPixels[o + 1] = 168;
      glowPixels[o + 2] = 83;
      glowPixels[o + 3] = Math.min(255, Math.max(0, Math.round(edge * wave * 200)));
    }
    glowCtx.putImageData(buffers.glowImageData, 0, 0);
    displayCtx.save();
    displayCtx.globalCompositeOperation = "lighter";
    displayCtx.globalAlpha = shimmerAmount;
    displayCtx.drawImage(glowCanvas, 0, 0, dispW, dispH);
    displayCtx.restore();
  }
}
