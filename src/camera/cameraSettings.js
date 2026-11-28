/**
 * Hardware camera capability inspection and exposure/white-balance locking.
 */

export function inspectCameraCapabilities(track) {
  if (!track) return { supported: false, label: "No active track", exposureLock: false, wbLock: false };
  const label = track.label || "Default Webcam";
  if (!track.getCapabilities) {
    return { supported: false, label, exposureLock: false, wbLock: false };
  }
  const caps = track.getCapabilities();
  return {
    supported: true,
    label,
    exposureLock: Array.isArray(caps.exposureMode) && caps.exposureMode.includes("manual"),
    wbLock: Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes("manual"),
    focusLock: Array.isArray(caps.focusMode) && caps.focusMode.includes("manual"),
    maxWidth: caps.width ? caps.width.max : null,
    maxHeight: caps.height ? caps.height.max : null
  };
}

export async function tryLockExposureAndWhiteBalance(track) {
  if (!track || !track.getCapabilities || !track.applyConstraints) {
    return { locked: false, reason: "Hardware lock unsupported" };
  }
  try {
    const caps = track.getCapabilities();
    const constraints = {};
    if (Array.isArray(caps.exposureMode) && caps.exposureMode.includes("manual")) {
      constraints.exposureMode = "manual";
    }
    if (Array.isArray(caps.whiteBalanceMode) && caps.whiteBalanceMode.includes("manual")) {
      constraints.whiteBalanceMode = "manual";
    }
    if (Array.isArray(caps.focusMode) && caps.focusMode.includes("manual")) {
      constraints.focusMode = "manual";
    }
    if (!Object.keys(constraints).length) {
      return { locked: false, reason: "Camera manages exposure automatically" };
    }
    await track.applyConstraints(constraints);
    return { locked: true, applied: Object.keys(constraints) };
  } catch (err) {
    return { locked: false, reason: err.message || "Could not apply camera lock" };
  }
}
