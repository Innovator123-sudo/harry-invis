/**
 * Camera lifecycle, device enumeration, and error normalization.
 */

export function describeCameraError(err) {
  if (!window.isSecureContext) {
    return {
      title: "Secure Origin Required",
      body: "Webcam access requires HTTPS or http://localhost. Run the Vite dev server (localhost) or deploy over HTTPS, then retry."
    };
  }
  const name = err && err.name ? err.name : "Error";
  if (name === "NotAllowedError" || name === "PermissionDeniedError" || name === "SecurityError") {
    return {
      title: "Camera Permission Denied",
      body: "Allow camera access in your browser site settings (click the camera/lock icon in the address bar) and click Retry Camera."
    };
  }
  if (name === "NotFoundError" || name === "DevicesNotFoundError") {
    return {
      title: "No Camera Detected",
      body: "No webcam or video capture device was found. Connect a camera and retry."
    };
  }
  if (name === "NotReadableError" || name === "TrackStartError") {
    return {
      title: "Camera Busy or Locked",
      body: "Another application or browser tab is currently using the camera. Close it and click Retry Camera."
    };
  }
  if (name === "OverconstrainedError") {
    return {
      title: "Unsupported Camera Constraints",
      body: "The selected camera does not support the requested resolution. Try choosing another camera or retrying."
    };
  }
  return {
    title: "Camera Unavailable",
    body: (err && err.message ? err.message : "Could not initialize the webcam stream.") + " Please retry."
  };
}

export async function listVideoDevices() {
  if (!navigator.mediaDevices || !navigator.mediaDevices.enumerateDevices) return [];
  const devices = await navigator.mediaDevices.enumerateDevices();
  return devices.filter(d => d.kind === "videoinput");
}

function waitForVideoMetadata(videoEl) {
  return new Promise((resolve, reject) => {
    if (videoEl.readyState >= 1 && videoEl.videoWidth) {
      resolve();
      return;
    }
    let settled = false;
    const onOk = () => {
      if (settled) return;
      settled = true;
      cleanup();
      resolve();
    };
    const onErr = () => {
      if (settled) return;
      settled = true;
      cleanup();
      reject(new Error("Video metadata failed to load"));
    };
    const cleanup = () => {
      videoEl.removeEventListener("loadedmetadata", onOk);
      videoEl.removeEventListener("error", onErr);
    };
    videoEl.addEventListener("loadedmetadata", onOk);
    videoEl.addEventListener("error", onErr);
    setTimeout(() => {
      if (!settled) {
        settled = true;
        cleanup();
        reject(new Error("Timed out waiting for camera stream metadata"));
      }
    }, 8000);
  });
}

export class CameraManager {
  constructor(videoEl) {
    this.videoEl = videoEl;
    this.stream = null;
    this.activeTrack = null;
    this.facingMode = "user";
    this.deviceId = "";
    this.onTrackEnded = null;
  }

  async start({ deviceId = "", facingMode = "user", width = 1280, height = 720, aspectRatio = null } = {}) {
    this.stop();

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      throw new Error("MediaDevices.getUserMedia is not available in this browser");
    }

    const videoConstraints = {
      width: { ideal: width },
      height: { ideal: height },
      frameRate: { ideal: 30 }
    };
    if (aspectRatio) {
      videoConstraints.aspectRatio = { ideal: aspectRatio };
    }
    if (deviceId) {
      videoConstraints.deviceId = { exact: deviceId };
    } else {
      videoConstraints.facingMode = { ideal: facingMode };
    }

    let got;
    try {
      got = await navigator.mediaDevices.getUserMedia({ audio: false, video: videoConstraints });
    } catch (err) {
      if (err && err.name === "OverconstrainedError") {
        got = await navigator.mediaDevices.getUserMedia({ audio: false, video: true });
      } else {
        throw err;
      }
    }

    this.stream = got;
    this.facingMode = facingMode;
    this.activeTrack = got.getVideoTracks()[0] || null;
    if (this.activeTrack) {
      const settings = this.activeTrack.getSettings ? this.activeTrack.getSettings() : {};
      this.deviceId = settings.deviceId || deviceId || "";
      if (settings.facingMode) this.facingMode = settings.facingMode;
      this.activeTrack.addEventListener("ended", () => {
        if (typeof this.onTrackEnded === "function") this.onTrackEnded();
      }, { once: true });
    }

    this.videoEl.srcObject = got;
    await waitForVideoMetadata(this.videoEl);
    await this.videoEl.play();

    return {
      width: this.videoEl.videoWidth || 640,
      height: this.videoEl.videoHeight || 480,
      deviceId: this.deviceId,
      facingMode: this.facingMode
    };
  }

  stop() {
    if (this.stream) {
      try {
        this.stream.getTracks().forEach(t => t.stop());
      } catch (e) { /* ignore */ }
    }
    this.stream = null;
    this.activeTrack = null;
    try {
      this.videoEl.srcObject = null;
    } catch (e) { /* ignore */ }
  }
}
