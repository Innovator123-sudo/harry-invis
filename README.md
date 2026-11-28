# Veilcast — Automatic Voice-Guided Invisibility Cloak

A real-time Harry Potter–style optical invisibility cloak running 100% inside the browser using WebRTC, HTML5 Canvas, Web Speech API voice guidance, and local MediaPipe Tasks Vision segmentation.

## Automatic 3-Stage Pipeline

1. **Empty Background Scan & Environment Calibration**: Opens the webcam automatically, detects if anyone is on screen, speaks to ask them to leave the screen, captures and averages 16 frames into temporary browser memory, and auto-calibrates detection thresholds to room lighting and camera sensor noise.
2. **Body & Clothing Scan**: Invites you back onto the screen via voice, segments your silhouette using MediaPipe (`selfie_segmenter_landscape.tflite`), and records your body and clothing color palette.
3. **Cloth Detection & 3-Second Invisibility Cloak**: Asks you via voice to bring a cloth into your hand, detects the novel cloth outside your scanned outfit, starts an automatic 3-second countdown, and replaces the cloth (and any body part or head covered behind it) with the cached background in real time.

## Run Locally

```bash
npm install
npm run dev
```

Open `http://localhost:5173/` in Chrome.
