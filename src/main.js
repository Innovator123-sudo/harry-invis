/**
 * Veilcast Studio — Fully Automatic Voice-Guided Invisibility Cloak
 * Auto-starts webcam on page load, guides user by voice across all 3 stages,
 * and self-configures thresholds from room lighting, sensor noise, and cloth contrast.
 */
import { CameraManager, describeCameraError } from "./camera/camera.js";
import { tryLockExposureAndWhiteBalance } from "./camera/cameraSettings.js";
import { PersonSegmentationEngine } from "./vision/personSegmentation.js";
import { UserAppearanceProfile, clamp, hueDist, sampleRegionProfile } from "./vision/colorCalibration.js";
import {
  autoTuneClothTolerance,
  buildClothMask,
  computeForegroundMask,
  detectNovelClothBlob,
  dilate3,
  measureBgColorSeparation,
  refineClothMask
} from "./vision/clothDetection.js";
import { BackgroundCaptureManager, computeFrameMotion } from "./effects/backgroundCapture.js";
import { renderInvisibilityComposite, renderMaskOverlay } from "./effects/cloakEffect.js";
import { CanvasRenderer, downloadBlob } from "./effects/canvasRenderer.js";
import { CountdownController } from "./utils/countdown.js";
import { PerformanceMonitor } from "./utils/performance.js";
import { VoiceGuide } from "./utils/voiceGuide.js";

const THEME_KEY = "veilcast.theme.v2";
const USER_SCAN_FRAMES = 16;

const ST = Object.freeze({
  IDLE: "IDLE",
  LOADING: "LOADING",
  ERROR: "ERROR",
  SCAN_BG: "SCAN_BG",
  SCAN_BG_CAPTURING: "SCAN_BG_CAPTURING",
  SCAN_USER: "SCAN_USER",
  SCAN_USER_CAPTURING: "SCAN_USER_CAPTURING",
  WAIT_CLOTH: "WAIT_CLOTH",
  CLOTH_TIMER: "CLOTH_TIMER",
  INVISIBLE: "INVISIBLE"
});

const $ = id => document.getElementById(id);
const el = {
  navBrandLink: $("navBrandLink"), navStudio: $("navStudio"), navPipeline: $("navPipeline"),
  pageStudio: $("pageStudio"), pagePipeline: $("pagePipeline"),
  navStatusPill: $("navStatusPill"), navStatusText: $("navStatusText"),
  voiceToggleBtn: $("voiceToggleBtn"), voiceIcon: $("voiceIcon"),
  themeToggleBtn: $("themeToggleBtn"), themeIcon: $("themeIcon"),
  stageRegion: $("stageRegion"), video: $("video"), display: $("display"), stageResLabel: $("stageResLabel"),
  maskDebugBtn: $("maskDebugBtn"), pauseIllusionBtn: $("pauseIllusionBtn"), pauseIllusionLabel: $("pauseIllusionLabel"),
  snapBtn: $("snapBtn"), recBtn: $("recBtn"), recBtnLabel: $("recBtnLabel"), fsBtn: $("fsBtn"),
  stageHud: $("stageHud"), hudStageBadge: $("hudStageBadge"), hudCoverageBadge: $("hudCoverageBadge"),
  voiceUnlockBtn: $("voiceUnlockBtn"), hudEnvBadge: $("hudEnvBadge"),
  ringWrap: $("ringWrap"), ringProg: $("ringProg"), ringLabel: $("ringLabel"), ringSub: $("ringSub"),
  stageBanner: $("stageBanner"), bannerTitle: $("bannerTitle"), bannerDesc: $("bannerDesc"), bannerTimerTag: $("bannerTimerTag"),
  flash: $("flash"), debugHud: $("debugHud"),
  emptyState: $("emptyState"), loadingState: $("loadingState"), errorState: $("errorState"),
  loadingTitle: $("loadingTitle"), loadingDesc: $("loadingDesc"), errorTitle: $("errorTitle"), errorDesc: $("errorDesc"),
  startCameraBtn: $("startCameraBtn"), retryCameraBtn: $("retryCameraBtn"), resetFromErrBtn: $("resetFromErrBtn"),
  pipelineStateTag: $("pipelineStateTag"),
  pStep1: $("pStep1"), pStep1Desc: $("pStep1Desc"), pStep1Tag: $("pStep1Tag"),
  pStep2: $("pStep2"), pStep2Desc: $("pStep2Desc"), pStep2Tag: $("pStep2Tag"),
  pStep3: $("pStep3"), pStep3Desc: $("pStep3Desc"), pStep3Tag: $("pStep3Tag"),
  meterLabel: $("meterLabel"), meterValue: $("meterValue"), meterBar: $("meterBar"),
  envProfileLabel: $("envProfileLabel"), fpsBadge: $("fpsBadge"),
  bgThumbCanvas: $("bgThumbCanvas"), bgThumbEmpty: $("bgThumbEmpty"), bgCacheStatus: $("bgCacheStatus"),
  userThumbCanvas: $("userThumbCanvas"), userThumbEmpty: $("userThumbEmpty"), userCacheStatus: $("userCacheStatus"),
  clothSwatch: $("clothSwatch"), clothThumbEmpty: $("clothThumbEmpty"), clothCacheStatus: $("clothCacheStatus"),
  restartAutoBtn: $("restartAutoBtn"), stopCamBtn: $("stopCamBtn"),
  goStudioFromDocs: $("goStudioFromDocs"),
  toasts: $("toasts"), srStatus: $("srStatus")
};

/* ---------- Subsystems ---------- */
const camera = new CameraManager(el.video);
const segmentation = new PersonSegmentationEngine();
const renderer = new CanvasRenderer(el.display);
const bgManager = new BackgroundCaptureManager();
const userProfile = new UserAppearanceProfile();
const countdown = new CountdownController({ durationMs: 3000, missingGraceMs: 750 });
const perf = new PerformanceMonitor();
const voice = new VoiceGuide();

const bgThumbCtx = el.bgThumbCanvas.getContext("2d");
const userThumbCtx = el.userThumbCanvas.getContext("2d");

/* ---------- Runtime State ---------- */
let state = ST.LOADING;
let loopRunning = false;
let loopHandle = 0;
let useVFCB = false;
let wakeLock = null;
let recorder = null;
let recording = false;
let recordChunks = [];

/* Auto-configured parameters (updated automatically from environment & cloth contrast) */
const autoCfg = {
  tolerance: 1.05,
  softness: 2,
  grow: 2,
  shimmer: 0.16,
  fgMeanThresh: 20,
  fgMaxThresh: 30,
  mirror: true,
  maskOverlay: false,
  bypass: false,
  debug: false
};

let clothProfile = null;
let bgStableStart = 0;
let bgStaticSince = 0;
let bgNoiseStreak = 0;
let bgPersonConfirmStart = 0;
let bgPersonAlertAt = 0;
let userStableStart = 0;
let userCaptureCount = 0;
let clothStableStart = 0;
let clothPrevCentroid = null; // { row, col } for drift guard
let lastMotion = 1;
let motionEma = 1;
let fgCoverage = 0;
let clothCoverage = 0;
let mlBootTime = 0;
let smoothedPersonCoverage = 0;   // EMA-smoothed ML person coverage (mobile false-positive fix)

// Safe background drift refresh (while INVISIBLE — never writes person pixels into BG)
let bgDriftDetectStart = 0;
let bgAdaptStepsLeft = 0;
let bgAdaptCooldown = 0;

// Safe cloth profile retune (while INVISIBLE, after user moves)
let clothMotionDetectStart = 0;
let clothResampleCooldown = 0;
const reduceMotion = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;

/* =========================================================
   UI & NAVIGATION HELPERS
   ========================================================= */
function announce(msg) { el.srStatus.textContent = msg; }

function toast(msg, kind = "info") {
  const node = document.createElement("div");
  node.className = "toast";
  node.dataset.kind = kind;
  node.textContent = msg;
  el.toasts.appendChild(node);
  setTimeout(() => node.remove(), 3400);
}

function setRing(progress, digit, sub) {
  el.ringProg.style.strokeDashoffset = String(276.46 * (1 - clamp(progress, 0, 1)));
  if (digit !== undefined) el.ringLabel.textContent = String(digit);
  if (sub !== undefined) el.ringSub.textContent = sub;
}

function triggerFlash() {
  if (reduceMotion) return;
  el.flash.classList.remove("go");
  void el.flash.offsetWidth;
  el.flash.classList.add("go");
}

function setMeter(label, pct, tone = "accent") {
  el.meterLabel.textContent = label;
  const p = clamp(pct, 0, 100);
  el.meterValue.textContent = Math.round(p) + "%";
  el.meterBar.dataset.tone = tone;
  el.meterBar.firstElementChild.style.width = p + "%";
}

function setStepStatus(stepEl, status, descEl, desc, tagEl, tag) {
  stepEl.dataset.status = status;
  descEl.textContent = desc;
  tagEl.textContent = tag;
}

function switchPage(page) {
  el.pageStudio.hidden = page !== "studio";
  el.pagePipeline.hidden = page !== "pipeline";
  if (page === "studio") el.navStudio.setAttribute("aria-current", "page");
  else el.navStudio.removeAttribute("aria-current");
  if (page === "pipeline") el.navPipeline.setAttribute("aria-current", "page");
  else el.navPipeline.removeAttribute("aria-current");
}

function applyTheme(theme) {
  document.documentElement.setAttribute("data-theme", theme);
  try { localStorage.setItem(THEME_KEY, theme); } catch (e) {}
  el.themeIcon.innerHTML = theme === "light"
    ? '<path d="M21 12.79A9 9 0 1 1 11.21 3 7 7 0 0 0 21 12.79z"/>'
    : '<circle cx="12" cy="12" r="4"/><path d="M12 2v2m0 16v2M4.93 4.93l1.41 1.41m11.32 11.32l1.41 1.41M2 12h2m16 0h2M4.93 19.07l1.41-1.41m11.32-11.32l1.41-1.41"/>';
}

function syncVoiceButton() {
  el.voiceToggleBtn.setAttribute("aria-pressed", String(voice.enabled));
  el.voiceToggleBtn.title = voice.enabled ? "Voice guidance on" : "Voice guidance muted";
  el.voiceIcon.innerHTML = voice.enabled
    ? '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/>'
    : '<polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><line x1="23" y1="9" x2="17" y2="15"/><line x1="17" y1="9" x2="23" y2="15"/>';
}

function syncCacheUI() {
  const m = bgManager.meta;
  el.bgCacheStatus.textContent = m.bgReady ? "Cached" : "Empty";
  el.userCacheStatus.textContent = m.userReady ? "Saved" : "Empty";
  el.clothCacheStatus.textContent = m.clothReady ? m.clothLabel : "Auto";
}

function clearSessionCache() {
  bgManager.clearAll();
  userProfile.reset();
  clothProfile = null;
  el.bgThumbCanvas.hidden = true; el.bgThumbEmpty.hidden = false;
  el.userThumbCanvas.hidden = true; el.userThumbEmpty.hidden = false;
  el.clothSwatch.hidden = true; el.clothThumbEmpty.hidden = false;
  syncCacheUI();
}

function lockClothProfile(prof) {
  clothProfile = prof;
  bgManager.meta.clothReady = true;
  bgManager.meta.clothLabel = prof.hex.toUpperCase();
  bgManager.persistMeta();

  el.clothSwatch.style.background = prof.hex;
  el.clothSwatch.textContent = prof.mode === "CHROMA" ? `H:${Math.round(prof.h)}°` : "NEUTRAL";
  el.clothSwatch.hidden = false;
  el.clothThumbEmpty.hidden = true;
  syncCacheUI();
}

/* =========================================================
   STATE MACHINE & SPOKEN GUIDANCE
   ========================================================= */
function transitionTo(next) {
  state = next;
  el.pipelineStateTag.textContent = next;

  const isStreaming = ![ST.IDLE, ST.LOADING, ST.ERROR].includes(next);
  el.emptyState.hidden = next !== ST.IDLE;
  el.loadingState.hidden = next !== ST.LOADING;
  el.errorState.hidden = next !== ST.ERROR;

  el.stageHud.hidden = !isStreaming;
  el.stageBanner.hidden = !isStreaming;
  el.ringWrap.hidden = next !== ST.CLOTH_TIMER;
  el.debugHud.hidden = !(autoCfg.debug && isStreaming);

  el.maskDebugBtn.disabled = !isStreaming;
  el.snapBtn.disabled = !isStreaming;
  el.recBtn.disabled = !isStreaming;
  el.fsBtn.disabled = !isStreaming;
  el.restartAutoBtn.disabled = !isStreaming;
  el.stopCamBtn.disabled = !isStreaming;
  el.pauseIllusionBtn.disabled = next !== ST.INVISIBLE;

  if (next === ST.IDLE) {
    el.navStatusPill.dataset.tone = "idle";
    el.navStatusText.textContent = "Standby";
    el.stageResLabel.textContent = "Camera Off";
    el.envProfileLabel.textContent = "Waiting";
    setMeter("Readiness Signal", 0);
    setStepStatus(el.pStep1, "pending", el.pStep1Desc, "Voice asks to leave screen if detected", el.pStep1Tag, "Pending");
    setStepStatus(el.pStep2, "pending", el.pStep2Desc, "Voice invites you onto screen", el.pStep2Tag, "Pending");
    setStepStatus(el.pStep3, "pending", el.pStep3Desc, "Voice asks for cloth, then 3s timer", el.pStep3Tag, "Pending");
    return;
  }

  if (next === ST.LOADING) {
    el.navStatusPill.dataset.tone = "warn";
    el.navStatusText.textContent = "Starting…";
    return;
  }

  if (next === ST.ERROR) {
    el.navStatusPill.dataset.tone = "err";
    el.navStatusText.textContent = "Camera Error";
    return;
  }

  el.navStatusPill.dataset.tone = "ok";
  el.navStatusText.textContent = next === ST.INVISIBLE ? "Cloak Active" : "Auto Live";

  if (next === ST.SCAN_BG || next === ST.SCAN_BG_CAPTURING) {
    bgStableStart = 0;
    bgStaticSince = 0;
    bgNoiseStreak = 0;
    bgPersonConfirmStart = 0;
    bgPersonAlertAt = 0;
    motionEma = 0;
    countdown.cancel();
    el.hudStageBadge.textContent = "STAGE 01 · SCAN BG";
    el.hudStageBadge.className = "hud-badge accent";
    el.bannerTitle.textContent = next === ST.SCAN_BG_CAPTURING ? "Scanning empty background…" : "Checking frame for empty room";
    el.bannerDesc.textContent = next === ST.SCAN_BG_CAPTURING
      ? "Saving clean room background and calibrating lighting."
      : "If you are visible, please leave the screen so I can scan the background.";
    el.bannerTimerTag.textContent = "STEP 1/3";
    setStepStatus(el.pStep1, "active", el.pStep1Desc, "Scanning empty background…", el.pStep1Tag, "Active");
    setStepStatus(el.pStep2, "pending", el.pStep2Desc, "Voice invites you onto screen", el.pStep2Tag, "Pending");
    setStepStatus(el.pStep3, "pending", el.pStep3Desc, "Voice asks for cloth, then 3s timer", el.pStep3Tag, "Pending");
    announce("Stage 1: Checking for an empty background.");
  } else if (next === ST.SCAN_USER || next === ST.SCAN_USER_CAPTURING) {
    userStableStart = 0;
    countdown.cancel();
    el.hudStageBadge.textContent = "STAGE 02 · SCAN BODY";
    el.hudStageBadge.className = "hud-badge accent";
    el.bannerTitle.textContent = next === ST.SCAN_USER_CAPTURING ? "Scanning your body & clothes…" : "Come onto the screen";
    el.bannerDesc.textContent = next === ST.SCAN_USER_CAPTURING
      ? "Saving your body silhouette and clothing colors."
      : "Step in front of the camera so I can scan your body and clothes.";
    el.bannerTimerTag.textContent = "STEP 2/3";
    setStepStatus(el.pStep1, "done", el.pStep1Desc, "Background cached in memory", el.pStep1Tag, "Cached");
    setStepStatus(el.pStep2, "active", el.pStep2Desc, "Waiting for you to step in…", el.pStep2Tag, "Active");
    setStepStatus(el.pStep3, "pending", el.pStep3Desc, "Voice asks for cloth, then 3s timer", el.pStep3Tag, "Pending");

    if (next === ST.SCAN_USER) {
      voice.speak("Background saved. Now come onto the screen so I can scan your body and clothes.", { force: true });
      announce("Background saved. Come onto the screen to scan your body and clothes.");
    }
  } else if (next === ST.WAIT_CLOTH) {
    clothStableStart = 0;
    clothPrevCentroid = null;
    countdown.cancel();
    el.hudStageBadge.textContent = "STAGE 03 · SHOW CLOTH";
    el.hudStageBadge.className = "hud-badge accent";
    el.bannerTitle.textContent = "Bring your invisibility cloak into view";
    el.bannerDesc.textContent = "Hold up a colored cloak (not skin) in front of the camera to start the 3-second invisibility timer.";
    el.bannerTimerTag.textContent = "STEP 3/3";
    setStepStatus(el.pStep1, "done", el.pStep1Desc, "Background cached in memory", el.pStep1Tag, "Cached");
    setStepStatus(el.pStep2, "done", el.pStep2Desc, "Body & clothes saved", el.pStep2Tag, "Saved");
    setStepStatus(el.pStep3, "active", el.pStep3Desc, "Hold up your cloak…", el.pStep3Tag, "Waiting");

    voice.speak("Body scan complete. Now hold up your cloak — a colored cloth — in front of the camera to activate the invisibility effect.", { force: true });
    announce("Body scan complete. Hold up your cloak in front of the camera.");
  } else if (next === ST.CLOTH_TIMER) {
    countdown.start(performance.now());
    setRing(0, "3", "Turning Invisible");
    el.hudStageBadge.textContent = "STAGE 03 · 3S TIMER";
    el.hudStageBadge.className = "hud-badge accent";
    el.bannerTitle.textContent = "Cloak detected — holding 3-second timer";
    el.bannerDesc.textContent = "Keep the cloak in view to activate invisibility.";
    el.bannerTimerTag.textContent = "3.0s";
    setStepStatus(el.pStep3, "active", el.pStep3Desc, "3-second timer active…", el.pStep3Tag, "3.0s");

    voice.speak("Cloak detected. Turning invisible in three seconds.", { force: true });
    announce("Cloak detected. Starting 3-second countdown.");
  } else if (next === ST.INVISIBLE) {
    // Reset auto-refresh state whenever we (re-)enter INVISIBLE
    bgDriftDetectStart = 0;
    bgAdaptStepsLeft = 0;
    clothMotionDetectStart = 0;
    el.hudStageBadge.textContent = autoCfg.bypass ? "CLOAK PAUSED" : "CLOAK ACTIVE";
    el.hudStageBadge.className = autoCfg.bypass ? "hud-badge" : "hud-badge ok";
    el.bannerTitle.textContent = autoCfg.bypass ? "Invisibility paused" : "Invisibility cloak active";
    el.bannerDesc.textContent = autoCfg.bypass
      ? "Click Resume Cloak or press Space to re-enable."
      : "Cover your body or head with the cloth to hide it behind the background.";
    el.bannerTimerTag.textContent = autoCfg.bypass ? "PAUSED" : "LIVE";
    el.pauseIllusionLabel.textContent = autoCfg.bypass ? "Resume Cloak" : "Pause Cloak";
    setStepStatus(el.pStep1, "done", el.pStep1Desc, "Background cached in memory", el.pStep1Tag, "Cached");
    setStepStatus(el.pStep2, "done", el.pStep2Desc, "Body & clothes saved", el.pStep2Tag, "Saved");
    setStepStatus(el.pStep3, "done", el.pStep3Desc, "Cloth & covered body hidden", el.pStep3Tag, "Active");

    if (!autoCfg.bypass) {
      voice.speak("Invisibility cloak active.", { force: true });
      announce("Invisibility cloak active.");
    }
  }
}

/* =========================================================
   CAMERA & MODEL INITIALIZATION
   ========================================================= */
async function startAutomaticSession() {
  stopLoop();
  el.loadingTitle.textContent = "Starting camera & vision";
  el.loadingDesc.textContent = "Accept webcam permission if prompted. Everything configures automatically.";
  transitionTo(ST.LOADING);

  try {
    const isMobilePortrait = window.innerWidth <= 768 && window.innerHeight > window.innerWidth;
    const info = await camera.start(
      isMobilePortrait
        ? { facingMode: "user", width: 720, height: 1280, aspectRatio: 9 / 16 }
        : { facingMode: "user", width: 1280, height: 720 }
    );
    autoCfg.mirror = info.facingMode !== "environment";

    perf.reset(performance.now());
    renderer.setupGeometry(info.width, info.height, perf.getProcLongSide(), perf.tier);
    bgManager.resize(renderer.dispW, renderer.dispH, renderer.workW, renderer.workH);
    renderer.layoutStage(el.stageRegion);

    el.stageResLabel.textContent = `${info.width}×${info.height}`;
    requestWakeLock();
    clearSessionCache();
    startLoop();
    transitionTo(ST.SCAN_BG);

    mlBootTime = performance.now();
    if (!segmentation.ready && !segmentation.loading) {
      el.hudEnvBadge.textContent = "Loading Vision…";
      const isMobileDevice = window.innerWidth <= 900 || ((navigator.maxTouchPoints || 0) > 0 && window.innerWidth <= 1024);
      const preferredModel = isMobileDevice ? "landscape" : "multiclass";
      segmentation.init(preferredModel).then(async ok => {
        if (!ok && preferredModel !== "landscape") {
          ok = await segmentation.init("landscape");
        }
        el.hudEnvBadge.textContent = ok ? bgManager.envConfig.profileLabel : "Pixel Auto-Mode";
      });
    } else {
      el.hudEnvBadge.textContent = bgManager.envConfig.profileLabel;
    }
  } catch (err) {
    console.warn("[Veilcast] automatic camera start error:", err);
    camera.stop();
    const msg = describeCameraError(err);
    el.errorTitle.textContent = msg.title;
    el.errorDesc.textContent = msg.body;
    transitionTo(ST.ERROR);
    announce(msg.title);
  }
}

function stopSession() {
  if (recording && recorder) {
    try { recorder.stop(); } catch (e) {}
    recording = false;
  }
  voice.stop();
  stopLoop();
  camera.stop();
  releaseWakeLock();
  clearSessionCache();
  transitionTo(ST.IDLE);
}

/* =========================================================
   FRAME LOOP & AUTOMATIC PIPELINE LOGIC
   ========================================================= */
function startLoop() {
  if (loopRunning) return;
  loopRunning = true;
  useVFCB = !!(el.video && typeof el.video.requestVideoFrameCallback === "function");
  loopHandle = useVFCB ? el.video.requestVideoFrameCallback(onFrame) : requestAnimationFrame(onFrame);
}

function stopLoop() {
  loopRunning = false;
  if (!loopHandle) return;
  if (useVFCB) { try { el.video.cancelVideoFrameCallback(loopHandle); } catch (e) {} }
  else cancelAnimationFrame(loopHandle);
  loopHandle = 0;
}

function onFrame(now) {
  if (!loopRunning) return;
  loopHandle = useVFCB ? el.video.requestVideoFrameCallback(onFrame) : requestAnimationFrame(onFrame);
  if (document.hidden || !camera.stream || el.video.readyState < 2 || !renderer.videoW) return;

  perf.tick(now);
  try {
    processFrame(now);
  } catch (err) {
    console.error("[Veilcast] frame error:", err);
  }
}

function applyEnvironmentConfig(env) {
  // On mobile, cameras have aggressive auto-exposure; bump fgThresholds so a global
  // brightness shift doesn't flag the whole background as foreground, and keep edges crisp.
  const isMobile = window.innerWidth <= 900 || (navigator.maxTouchPoints || 0) > 0;
  const threshScale = isMobile ? 1.35 : 1.0;
  autoCfg.fgMeanThresh = env.fgMeanThresh * threshScale;
  autoCfg.fgMaxThresh = env.fgMaxThresh * threshScale;
  autoCfg.tolerance = isMobile ? Math.min(env.tolerance, 1.08) : env.tolerance;
  autoCfg.softness = isMobile ? 1 : env.softness;
  autoCfg.grow = isMobile ? 0 : env.grow;
  autoCfg.shimmer = isMobile ? 0.10 : env.shimmer;
  el.envProfileLabel.textContent = env.profileLabel;
  el.hudEnvBadge.textContent = env.profileLabel;
}

/**
 * Marks pixels occluded by the user or cloak (plus a ~3px safety margin) in `protectOut`
 * so safe background adaptation never writes live person/cloak pixels into the room plate.
 */
function buildBackgroundProtectMask(b, w, h, mlReady) {
  const n = w * h;
  const { personMask, finalAlpha, binaryMask, fgMask, morphA, morphB } = b;
  const checkFgWhenNoMl = !mlReady;
  for (let i = 0; i < n; i++) {
    const occl = (mlReady && personMask[i] >= 35) ||
                 finalAlpha[i] >= 8 ||
                 binaryMask[i] === 255 ||
                 (checkFgWhenNoMl && fgMask[i] === 255);
    morphA[i] = occl ? 255 : 0;
  }
  dilate3(morphA, morphB, w, h);
  dilate3(morphB, morphA, w, h);
  dilate3(morphA, morphB, w, h);
  return morphB;
}

/** Measures mean color drift on clear (non-person, non-cloak) background pixels. */
function measureClearBgDrift(workData, bgWorkData, protectMask, n) {
  const cur = workData.data;
  const bg = bgWorkData.data;
  let driftSum = 0, clearN = 0, totalSampled = 0;
  const step = Math.max(1, Math.round(n / 450));
  for (let i = 0; i < n; i += step) {
    totalSampled++;
    if (protectMask[i] !== 0) continue;
    const o = i * 4;
    driftSum += Math.abs(cur[o] - bg[o]) + Math.abs(cur[o + 1] - bg[o + 1]) + Math.abs(cur[o + 2] - bg[o + 2]);
    clearN++;
  }
  if (clearN < totalSampled * 0.20 || clearN < 30) return { valid: false, avgDrift: 0 };
  return { valid: true, avgDrift: driftSum / (clearN * 3) };
}

/** Smoothly blends updated lighting stats into an existing locked clothProfile without losing its identity. */
function blendClothProfile(cur, next, w = 0.35) {
  const iw = 1 - w;
  if (cur.mode === "CHROMA" && next.mode === "CHROMA") {
    const radCur = (cur.h * Math.PI) / 180;
    const radNext = (next.h * Math.PI) / 180;
    let h = (Math.atan2(iw * Math.sin(radCur) + w * Math.sin(radNext), iw * Math.cos(radCur) + w * Math.cos(radNext)) * 180) / Math.PI;
    if (h < 0) h += 360;
    return {
      ...cur,
      h,
      sMin: clamp(iw * cur.sMin + w * next.sMin, 0.18, 0.55),
      vMin: clamp(iw * cur.vMin + w * next.vMin, 0.08, 0.30),
      medV: next.medV != null ? (iw * (cur.medV || cur.vMin * 2.5) + w * next.medV) : cur.medV,
      medRgbChroma: next.medRgbChroma != null ? (iw * (cur.medRgbChroma || cur.chromaMin * 3) + w * next.medRgbChroma) : cur.medRgbChroma,
      y: iw * cur.y + w * next.y,
      cb: iw * cur.cb + w * next.cb,
      cr: iw * cur.cr + w * next.cr,
      hex: next.hex
    };
  }
  return {
    ...cur,
    y: iw * cur.y + w * next.y,
    cb: iw * cur.cb + w * next.cb,
    cr: iw * cur.cr + w * next.cr,
    hex: next.hex
  };
}

function processFrame(now) {
  const workData = renderer.captureWorkFrame(el.video, autoCfg.mirror);
  const b = renderer.buffers;
  const w = renderer.workW, h = renderer.workH;

  lastMotion = computeFrameMotion(workData, b.prevLuma, w, h);
  motionEma = motionEma * 0.72 + lastMotion * 0.28;

  if (segmentation.ready && perf.shouldRunSegmentation(now)) {
    segmentation.segment(el.video, now, w, h, autoCfg.mirror, b.personMask, b.skinHairMask, b.clothesMask);
  }

  // EMA-smooth person coverage to kill single-frame false positives on mobile
  if (segmentation.ready) {
    smoothedPersonCoverage = smoothedPersonCoverage * 0.75 + segmentation.personCoverage * 0.25;
  } else {
    smoothedPersonCoverage = 0;
  }

  if (bgManager.meta.bgReady) {
    fgCoverage = computeForegroundMask(
      workData, bgManager.bgWorkData, b.fgMask, w, h,
      autoCfg.fgMeanThresh, autoCfg.fgMaxThresh,
      segmentation.ready ? b.personMask : null
    );
  } else {
    fgCoverage = 0;
  }

  /* ---- Stage 1: Automatic Empty Background Scan + Voice Check ---- */
  if (state === ST.SCAN_BG) {
    const isMobile = window.innerWidth <= 900 || (navigator.maxTouchPoints || 0) > 0;
    const mlGrace = segmentation.loading && (now - mlBootTime < (isMobile ? 5500 : 2500));
    const cov = smoothedPersonCoverage;

    // Noise-tolerant stillness tracker: single ISO grain spikes on dim phone cameras won't wipe progress
    if (!mlGrace && lastMotion < 0.022) {
      bgNoiseStreak = 0;
      if (bgStaticSince === 0) bgStaticSince = now;
    } else if (!mlGrace && lastMotion < 0.030 && bgNoiseStreak < 3) {
      bgNoiseStreak++;
    } else {
      bgNoiseStreak = 0;
      bgStaticSince = 0;
    }

    const staticFallbackReady = bgStaticSince > 0 && (now - bgStaticSince >= 2800) && motionEma < 0.020;
    let strongPerson = false;
    if (segmentation.ready) {
      strongPerson = segmentation.modelKey === "multiclass"
        ? ((cov >= 0.14 && segmentation.skinCoverage >= 0.008) || cov >= 0.28)
        : (cov >= 0.26 || (cov >= 0.14 && motionEma >= 0.018));
    } else {
      strongPerson = motionEma >= 0.028;
    }

    if (!mlGrace && strongPerson && !staticFallbackReady) {
      if (bgPersonConfirmStart === 0) bgPersonConfirmStart = now;
      if (now - bgPersonConfirmStart >= 1000) {
        bgStableStart = 0;
        el.bannerTitle.textContent = "Please leave the screen";
        el.bannerDesc.textContent = "Person detected — step out of frame so I can capture the empty background.";
        setMeter("Waiting for Empty Screen", 12);

        if (bgPersonAlertAt === 0 || now - bgPersonAlertAt > 8500) {
          bgPersonAlertAt = now;
          voice.speak("Person detected. Please leave the screen so I can scan the empty background.", { force: true });
        }
      } else {
        setMeter("Analyzing Room", 22);
      }
    } else {
      bgPersonConfirmStart = 0;
      if (!mlGrace && (lastMotion < 0.022 || staticFallbackReady)) {
        if (bgStableStart === 0) bgStableStart = now;
        const lockMs = cov >= 0.10 ? 1500 : 850;
        const p = clamp((now - bgStableStart) / lockMs, 0, 1);
        el.bannerTitle.textContent = "Screen clear — locking background";
        setMeter("Empty Room Lock", p * 100, p > 0.75 ? "ok" : "accent");
        if (p >= 1) {
          bgManager.beginCapture();
          transitionTo(ST.SCAN_BG_CAPTURING);
        }
      } else {
        bgStableStart = 0;
        setMeter("Analyzing Room", 25);
      }
    }
  } else if (state === ST.SCAN_BG_CAPTURING) {
    const res = bgManager.accumulateFrame(el.video, renderer.layerCanvas, renderer.layerCtx, autoCfg.mirror, lastMotion);
    setMeter("Caching Room Plate", res.progress * 100, "ok");
    if (res.done) {
      applyEnvironmentConfig(res.envConfig);
      bgThumbCtx.drawImage(bgManager.bgCanvas, 0, 0, el.bgThumbCanvas.width, el.bgThumbCanvas.height);
      el.bgThumbCanvas.hidden = false;
      el.bgThumbEmpty.hidden = true;
      syncCacheUI();
      triggerFlash();
      tryLockExposureAndWhiteBalance(camera.activeTrack);
      transitionTo(ST.SCAN_USER);
    }
  }

  /* ---- Stage 2: Automatic Person & Clothing Scan ---- */
  else if (state === ST.SCAN_USER) {
    const userRatio = segmentation.ready ? Math.max(segmentation.personCoverage, fgCoverage * 0.8) : fgCoverage;
    const present = userRatio >= 0.055;
    const steady = lastMotion < 0.036;

    if (present && steady) {
      if (userStableStart === 0) userStableStart = now;
      const p = clamp((now - userStableStart) / 900, 0, 1);
      setMeter("Body & Clothes Lock", p * 100, p > 0.75 ? "ok" : "accent");
      if (p >= 1) {
        userCaptureCount = 0;
        userProfile.reset();
        transitionTo(ST.SCAN_USER_CAPTURING);
      }
    } else {
      userStableStart = 0;
      setMeter("Waiting for Person", clamp(userRatio * 350, 0, 55));
    }
  } else if (state === ST.SCAN_USER_CAPTURING) {
    userProfile.accumulate(workData, b.personMask, b.fgMask, segmentation.ready);
    userCaptureCount++;
    setMeter("Scanning Body & Clothes", (userCaptureCount / USER_SCAN_FRAMES) * 100, "ok");
    if (userCaptureCount >= USER_SCAN_FRAMES) {
      if (!userProfile.finalize()) {
        transitionTo(ST.SCAN_USER);
      } else {
        renderer.layerCtx.save();
        renderer.layerCtx.setTransform(1, 0, 0, 1, 0, 0);
        if (autoCfg.mirror) { renderer.layerCtx.translate(renderer.dispW, 0); renderer.layerCtx.scale(-1, 1); }
        renderer.layerCtx.drawImage(el.video, 0, 0, renderer.dispW, renderer.dispH);
        renderer.layerCtx.restore();
        userThumbCtx.drawImage(renderer.layerCanvas, 0, 0, el.userThumbCanvas.width, el.userThumbCanvas.height);
        el.userThumbCanvas.hidden = false;
        el.userThumbEmpty.hidden = true;

        bgManager.meta.userReady = true;
        bgManager.meta.userTime = Date.now();
        bgManager.meta.userCoveragePct = (segmentation.ready ? segmentation.personCoverage : fgCoverage) * 100;
        bgManager.persistMeta();
        syncCacheUI();
        triggerFlash();
        transitionTo(ST.WAIT_CLOTH);
      }
    }
  }

  /* ---- Stage 3a: Automatic Cloth-in-Hand Detection ---- */
  else if (state === ST.WAIT_CLOTH) {
    const blob = detectNovelClothBlob(workData, b.fgMask, b.skinHairMask, userProfile, b, w, h);
    const areaPct = (blob.count / (w * h)) * 100;
    setMeter("Cloak in Hand Signal", clamp(areaPct * 35, 0, 100), areaPct >= 1.5 ? "ok" : "accent");

    if (blob.count > 0 && blob.indices) {
      // Compute blob centroid for drift check
      let sumRow = 0, sumCol = 0;
      const step = Math.max(1, Math.floor(blob.indices.length / 100));
      let samples = 0;
      for (let k = 0; k < blob.indices.length; k += step) {
        sumRow += (blob.indices[k] / w) | 0;
        sumCol += blob.indices[k] % w;
        samples++;
      }
      const cRow = sumRow / samples;
      const cCol = sumCol / samples;

      // Reset timer if blob has drifted too much between frames (not a steadily-held cloak)
      const driftThresh = w * 0.18;
      if (clothPrevCentroid &&
          (Math.abs(cRow - clothPrevCentroid.row) > driftThresh ||
           Math.abs(cCol - clothPrevCentroid.col) > driftThresh)) {
        clothStableStart = 0;
      }
      clothPrevCentroid = { row: cRow, col: cCol };

      if (clothStableStart === 0) clothStableStart = now;

      // Fix 4: raise stability requirement to 1200ms
      if (now - clothStableStart >= 1200) {
        const prof = sampleRegionProfile(workData, blob.indices, "auto");
        if (prof) {
          const isSkinProfile = (
            prof.mode === "CHROMA" &&
            ((prof.h <= 28 || prof.h >= 335)) &&
            prof.sMin < 0.25
          );
          const sep = measureBgColorSeparation(workData, bgManager.bgWorkData, blob.indices);
          // Reject blobs that share background wall/shadow color or lack real cloth contrast
          const isBackgroundDrift =
            (prof.mode === "CHROMA" && sep.avgCbCrDist < 15 && sep.avgLumaDiff < 42) ||
            (prof.mode === "CHROMA" && prof.medS < 0.23 && sep.avgCbCrDist < 22) ||
            (prof.mode === "NEUTRAL" && (sep.avgRgbDist < 38 || sep.avgLumaDiff < 42));

          if (isSkinProfile) {
            clothStableStart = 0;
            clothPrevCentroid = null;
            voice.speak("That looks like skin. Please hold up a colored cloak.", { force: true });
            toast("Detected skin, not a cloak. Hold up a colored cloak.", "err");
          } else if (isBackgroundDrift) {
            // Looks like shadow or wall brightness drift (not a new contrasting cloth)
            clothStableStart = 0;
            clothPrevCentroid = null;
          } else {
            /* Automatically adapt cloth tolerance based on separation from background */
            autoCfg.tolerance = autoTuneClothTolerance(prof, bgManager.bgWorkData, blob.indices, bgManager.envConfig.tolerance);
            lockClothProfile(prof);
            transitionTo(ST.CLOTH_TIMER);
          }
        }
      }
    } else {
      clothStableStart = 0;
      clothPrevCentroid = null;
    }
  }

  /* ---- Stage 3b: Automatic 3-Second Countdown ---- */
  else if (state === ST.CLOTH_TIMER) {
    clothCoverage = buildClothMask(workData, clothProfile, b.fgMask, b.skinHairMask, b.binaryMask, w, h, autoCfg.tolerance, userProfile, b);
    refineClothMask(b, w, h, autoCfg.grow, autoCfg.softness);

    const status = countdown.update(now, clothCoverage >= 0.7);
    if (status.status === "cancelled") {
      voice.speak("Cloak removed. Bring your cloak back into view.", { force: true });
      transitionTo(ST.WAIT_CLOTH);
    } else if (status.status === "completed") {
      triggerFlash();
      autoCfg.bypass = false;
      transitionTo(ST.INVISIBLE);
    } else {
      setRing(status.progress, status.digit, "Turning Invisible");
      setMeter("3-Second Timer", status.progress * 100, "accent");
      el.pStep3Tag.textContent = status.remainingSec.toFixed(1) + "s";
      el.bannerTimerTag.textContent = status.remainingSec.toFixed(1) + "s";
    }
  }

  /* ---- Stage 3c: Real-Time Invisibility Cloak ---- */
  else if (state === ST.INVISIBLE) {
    clothCoverage = buildClothMask(workData, clothProfile, b.fgMask, b.skinHairMask, b.binaryMask, w, h, autoCfg.tolerance, userProfile, b);
    refineClothMask(b, w, h, autoCfg.grow, autoCfg.softness);
    el.hudCoverageBadge.textContent = clothCoverage.toFixed(1) + "% cloak";
    setMeter("Cloak Area Covered", clamp(clothCoverage * 2.5, 0, 100), "ok");

    const n = w * h;

    // ── Safe Auto Background Adaptation ──────────────────────────────────
    // Only checks and updates guaranteed clear (non-person, non-cloak) background areas;
    // behind the person/cloak, it only scales existing clean BG by room light ratio.
    if (!autoCfg.bypass && bgManager.meta.bgReady && (segmentation.ready || fgCoverage < 0.06)) {
      const protectMask = buildBackgroundProtectMask(b, w, h, segmentation.ready);
      if (bgAdaptStepsLeft > 0) {
        if (bgManager.adaptSafeStep(el.video, renderer.layerCanvas, renderer.layerCtx, autoCfg.mirror, protectMask, w, h)) {
          bgAdaptStepsLeft--;
          if (bgAdaptStepsLeft === 0) {
            bgDriftDetectStart = 0;
            bgAdaptCooldown = now;
            if (clothProfile) {
              autoCfg.tolerance = autoTuneClothTolerance(clothProfile, bgManager.bgWorkData, null, bgManager.envConfig.tolerance);
            }
            bgThumbCtx.drawImage(bgManager.bgCanvas, 0, 0, el.bgThumbCanvas.width, el.bgThumbCanvas.height);
            toast("Background lighting updated.", "ok");
          }
        } else {
          bgAdaptStepsLeft = 0;
        }
      } else if (motionEma < 0.010 && (now - bgAdaptCooldown > 6000)) {
        const drift = measureClearBgDrift(workData, bgManager.bgWorkData, protectMask, n);
        if (drift.valid && drift.avgDrift > 34) {
          if (bgDriftDetectStart === 0) bgDriftDetectStart = now;
          if (now - bgDriftDetectStart > 3500) {
            bgAdaptStepsLeft = 6;
            toast("Background changed — adapting…", "info");
          }
        } else {
          bgDriftDetectStart = 0;
        }
      }
    }

    // ── Safe Auto Cloth Profile Retune ───────────────────────────────────
    // Gently blends lighting shifts from core matched cloth pixels only (never drifts onto BG or skin).
    if (!autoCfg.bypass && clothProfile && clothCoverage > 2.0) {
      if (lastMotion > 0.04 && lastMotion < 0.24) {
        if (clothMotionDetectStart === 0) clothMotionDetectStart = now;
      } else if (lastMotion <= 0.015 && clothMotionDetectStart > 0) {
        const motionDur = now - clothMotionDetectStart;
        const cooldownOk = now - clothResampleCooldown > 8000;
        clothMotionDetectStart = 0;
        if (motionDur > 600 && motionDur < 6500 && cooldownOk) {
          const clothIndices = [];
          for (let i = 0; i < n; i++) {
            if (b.binaryMask[i] === 255 && b.fgMask[i] === 255 && (!b.skinHairMask || b.skinHairMask[i] < 80)) {
              clothIndices.push(i);
            }
          }
          if (clothIndices.length > 220) {
            const newProf = sampleRegionProfile(workData, clothIndices, "auto-retune");
            const sep = measureBgColorSeparation(workData, bgManager.bgWorkData, clothIndices);
            const hueOk = newProf && newProf.mode === clothProfile.mode &&
              (clothProfile.mode !== "CHROMA" || hueDist(newProf.h, clothProfile.h) <= 26);
            if (newProf && hueOk && sep.avgCbCrDist >= 14) {
              const blended = blendClothProfile(clothProfile, newProf, 0.35);
              autoCfg.tolerance = autoTuneClothTolerance(blended, bgManager.bgWorkData, clothIndices, bgManager.envConfig.tolerance);
              lockClothProfile(blended);
              clothResampleCooldown = now;
            }
          }
        }
      } else if (lastMotion > 0.24) {
        clothMotionDetectStart = 0;
      }
    }
  }

  /* ---- Composite Frame ---- */
  renderer.drawVideoToDisplay(el.video, autoCfg.mirror);

  if (autoCfg.maskOverlay && clothProfile) {
    renderMaskOverlay(
      b.finalAlpha, [207, 163, 85], b,
      renderer.maskCtx, renderer.layerCanvas, renderer.layerCtx,
      renderer.displayCtx, renderer.dispW, renderer.dispH, w, h, 0.62
    );
  } else if (state === ST.CLOTH_TIMER && !reduceMotion) {
    renderMaskOverlay(
      b.finalAlpha, [207, 163, 85], b,
      renderer.maskCtx, renderer.layerCanvas, renderer.layerCtx,
      renderer.displayCtx, renderer.dispW, renderer.dispH, w, h, 0.28
    );
  } else if (state === ST.INVISIBLE && bgManager.meta.bgReady && !autoCfg.bypass) {
    renderInvisibilityComposite({
      displayCtx: renderer.displayCtx,
      layerCanvas: renderer.layerCanvas,
      layerCtx: renderer.layerCtx,
      maskCanvas: renderer.maskCanvas,
      maskCtx: renderer.maskCtx,
      glowCanvas: renderer.glowCanvas,
      glowCtx: renderer.glowCtx,
      bgCanvas: bgManager.bgCanvas,
      buffers: b,
      dispW: renderer.dispW,
      dispH: renderer.dispH,
      workW: w,
      workH: h,
      now,
      shimmerAmount: autoCfg.shimmer,
      reduceMotion
    });
  }

  if (frameIndexTick()) {
    el.fpsBadge.textContent = `${perf.getFps()} fps`;
  }
  if (autoCfg.debug) {
    el.debugHud.textContent = `${state} · ${perf.getFps()}fps · tol ${autoCfg.tolerance.toFixed(2)} · luma ${Math.round(bgManager.envConfig.meanLuma)} · cloth ${clothCoverage.toFixed(1)}%`;
  }
}

let _hudCounter = 0;
function frameIndexTick() {
  _hudCounter = (_hudCounter + 1) % 15;
  return _hudCounter === 0;
}

/* =========================================================
   SNAPSHOT, RECORDING & WAKE LOCK
   ========================================================= */
function takeSnapshot() {
  if (!renderer.videoW) return;
  el.display.toBlob(blob => {
    if (!blob) { toast("Snapshot failed.", "err"); return; }
    downloadBlob(blob, "veilcast-" + Date.now() + ".png");
    toast("Snapshot saved.", "ok");
  }, "image/png");
}

function toggleRecording() {
  if (recording) {
    if (recorder && recorder.state !== "inactive") recorder.stop();
    recording = false;
    return;
  }
  if (!el.display.captureStream || !window.MediaRecorder) {
    toast("Recording unsupported in this browser.", "err");
    return;
  }
  const mime = ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm", "video/mp4"].find(t => MediaRecorder.isTypeSupported(t)) || "";
  try {
    const recStream = el.display.captureStream(30);
    recorder = new MediaRecorder(recStream, mime ? { mimeType: mime } : undefined);
    recordChunks = [];
    recorder.ondataavailable = e => { if (e.data && e.data.size) recordChunks.push(e.data); };
    recorder.onstop = () => {
      const ext = mime.includes("mp4") ? "mp4" : "webm";
      const blob = new Blob(recordChunks, { type: mime || ("video/" + ext) });
      if (blob.size) downloadBlob(blob, "veilcast-" + Date.now() + "." + ext);
      recStream.getTracks().forEach(t => t.stop());
      el.recBtn.classList.remove("btn-rec-active");
      el.recBtnLabel.textContent = "Rec";
      toast("Video saved.", "ok");
    };
    recorder.start();
    recording = true;
    el.recBtn.classList.add("btn-rec-active");
    el.recBtnLabel.textContent = "Stop";
    toast("Recording started.");
  } catch (e) {
    toast("Could not start recording.", "err");
  }
}

async function requestWakeLock() {
  if (!navigator.wakeLock || !navigator.wakeLock.request) return;
  try {
    wakeLock = await navigator.wakeLock.request("screen");
    if (wakeLock) wakeLock.addEventListener("release", () => { wakeLock = null; });
  } catch (e) { wakeLock = null; }
}
function releaseWakeLock() {
  if (wakeLock) { try { wakeLock.release(); } catch (e) {} wakeLock = null; }
}

/* =========================================================
   EVENT WIRING & AUTOMATIC BOOT
   ========================================================= */
function wireEvents() {
  voice.onBlockedChange = blocked => {
    el.voiceUnlockBtn.hidden = !blocked || !voice.enabled;
  };

  const unlockAudioAndVoice = () => {
    voice.unlockAndReplay();
  };
  window.addEventListener("pointerdown", unlockAudioAndVoice, { passive: true });
  window.addEventListener("keydown", unlockAudioAndVoice, { passive: true });
  el.voiceUnlockBtn.addEventListener("click", () => voice.unlockAndReplay());

  camera.onTrackEnded = () => {
    if (state === ST.IDLE || state === ST.ERROR) return;
    stopLoop();
    camera.stop();
    el.errorTitle.textContent = "Camera Disconnected";
    el.errorDesc.textContent = "The webcam was disconnected. Reconnect and click Retry Camera.";
    transitionTo(ST.ERROR);
  };

  perf.onTierChange = () => {
    if (!renderer.videoW) return;
    renderer.setupGeometry(renderer.videoW, renderer.videoH, perf.getProcLongSide(), perf.tier);
    bgManager.resize(renderer.dispW, renderer.dispH, renderer.workW, renderer.workH);
    renderer.layoutStage(el.stageRegion);
  };

  el.navBrandLink.addEventListener("click", e => { e.preventDefault(); switchPage("studio"); });
  el.navStudio.addEventListener("click", () => switchPage("studio"));
  el.navPipeline.addEventListener("click", () => switchPage("pipeline"));
  el.goStudioFromDocs.addEventListener("click", () => switchPage("studio"));

  el.themeToggleBtn.addEventListener("click", () => {
    const cur = document.documentElement.getAttribute("data-theme");
    applyTheme(cur === "light" ? "dark" : "light");
  });

  el.voiceToggleBtn.addEventListener("click", () => {
    voice.setEnabled(!voice.enabled);
    countdown.soundEnabled = voice.enabled;
    syncVoiceButton();
  });

  el.startCameraBtn.addEventListener("click", startAutomaticSession);
  el.retryCameraBtn.addEventListener("click", startAutomaticSession);
  el.resetFromErrBtn.addEventListener("click", stopSession);
  el.stopCamBtn.addEventListener("click", stopSession);

  el.restartAutoBtn.addEventListener("click", () => {
    clearSessionCache();
    transitionTo(ST.SCAN_BG);
  });

  el.maskDebugBtn.addEventListener("click", () => {
    autoCfg.maskOverlay = !autoCfg.maskOverlay;
    el.maskDebugBtn.setAttribute("aria-pressed", String(autoCfg.maskOverlay));
  });

  el.pauseIllusionBtn.addEventListener("click", () => {
    if (state !== ST.INVISIBLE) return;
    autoCfg.bypass = !autoCfg.bypass;
    transitionTo(ST.INVISIBLE);
  });

  el.snapBtn.addEventListener("click", takeSnapshot);
  el.recBtn.addEventListener("click", toggleRecording);

  const stageCard = el.stageRegion.closest(".stage-card");
  const toggleImmersiveFallback = forceOff => {
    const next = forceOff ? false : !stageCard.classList.contains("is-immersive");
    stageCard.classList.toggle("is-immersive", next);
    document.body.classList.toggle("immersive-fs", next);
    el.fsBtn.setAttribute("aria-pressed", String(next));
    requestAnimationFrame(() => renderer.layoutStage(el.stageRegion));
  };

  el.fsBtn.addEventListener("click", () => {
    const fsEl = document.fullscreenElement || document.webkitFullscreenElement;
    if (fsEl) {
      (document.exitFullscreen || document.webkitExitFullscreen)?.call(document);
      return;
    }
    if (stageCard.classList.contains("is-immersive")) {
      toggleImmersiveFallback(true);
      return;
    }
    const reqFs = el.stageRegion.requestFullscreen || el.stageRegion.webkitRequestFullscreen;
    if (typeof reqFs === "function") {
      Promise.resolve(reqFs.call(el.stageRegion)).catch(() => toggleImmersiveFallback(false));
    } else {
      toggleImmersiveFallback(false);
    }
  });

  const onFsOrResize = () => {
    const isNativeFs = !!(document.fullscreenElement || document.webkitFullscreenElement);
    if (!isNativeFs && !stageCard.classList.contains("is-immersive")) {
      el.fsBtn.setAttribute("aria-pressed", "false");
    } else if (isNativeFs) {
      el.fsBtn.setAttribute("aria-pressed", "true");
    }
    renderer.layoutStage(el.stageRegion);
  };
  document.addEventListener("fullscreenchange", onFsOrResize);
  document.addEventListener("webkitfullscreenchange", onFsOrResize);
  window.addEventListener("orientationchange", () => setTimeout(onFsOrResize, 120));
  window.addEventListener("resize", onFsOrResize);

  window.addEventListener("keydown", e => {
    const k = e.key.toLowerCase();
    if ((k === " " || e.code === "Space") && state === ST.INVISIBLE) {
      e.preventDefault();
      autoCfg.bypass = !autoCfg.bypass;
      transitionTo(ST.INVISIBLE);
    } else if (k === "r" && renderer.videoW) {
      el.restartAutoBtn.click();
    } else if (k === "s" && renderer.videoW) {
      takeSnapshot();
    } else if (k === "f" && renderer.videoW) {
      el.fsBtn.click();
    } else if (k === "d" && renderer.videoW) {
      autoCfg.debug = !autoCfg.debug;
      el.debugHud.hidden = !autoCfg.debug;
    }
  });

  window.addEventListener("pagehide", () => { voice.stop(); stopLoop(); camera.stop(); releaseWakeLock(); });
}

function boot() {
  try {
    const saved = localStorage.getItem(THEME_KEY);
    if (saved === "light" || saved === "dark") applyTheme(saved);
  } catch (e) {}

  syncVoiceButton();
  wireEvents();
  clearSessionCache();
  /* Automatically start camera and voice-guided pipeline as soon as site opens */
  startAutomaticSession();
}

boot();
