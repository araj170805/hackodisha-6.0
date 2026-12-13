# SignalCare Camera & Real-Time Movement Detection Debug Report

**Date:** 2026-12-13  
**Scope:** Strictly restricted to Patient Kiosk camera initialization, MediaPipe hand/pose detection, real-time `<canvas>` landmark visualization, and ONNX Runtime Web WASM loading. Zero backend, auth, database, dashboard, or unrelated files were modified.

---

## 1. Original Issue
When clicking **"Try experimental sign recognition"** on `/patient/intake` in the Patient Kiosk, no hand/pose detection or movement visualization appeared on screen.

---

## 2. Root Causes Found (Verified via Live Browser & Code Inspection)

1. **Fatal `onnxruntime-web` WASM Initialization Crash in `frontend/vite.config.ts` (Primary Blocker):**
   - `frontend/vite.config.ts` pre-bundled `onnxruntime-web` into `/node_modules/.vite/deps/onnxruntime-web.js` without `optimizeDeps: { exclude: ["onnxruntime-web"] }` and had no middleware/bundle rule serving `ort-wasm*` files.
   - During `SignalCareRecognizer.start()` (`Promise.all([this.extractor.init(), this.classifier.init()])`), `onnxruntime-web` requested `/node_modules/.vite/deps/ort-wasm-simd-threaded.jsep.wasm`. Vite's SPA fallback served `index.html` (`200 OK`, `text/html`, magic bytes `3c 21 64 6f`) instead of `.wasm`, causing:
     ```text
     no available backend found. ERR: [wasm] RuntimeError: Aborted(CompileError: WebAssembly.instantiate(): expected magic word 00 61 73 6d, found 3c 21 64 6f @+0)
     ```
   - `startRecognition()` caught that startup error, immediately called `stopRecognition()`, and kept `<video>` hidden (`Camera is off`).

2. **Missing `<canvas>` Overlay & Frame-Level Landmark Emission (`PatientKiosk.tsx` & `recognizer.ts`):**
   - `PatientKiosk.tsx` rendered only `<video>` with **zero `<canvas>` overlay** and **no per-frame landmark/status callback**.
   - `SignalCareRecognizer.tick()` (`packages/recognition/src/recognizer.ts`) extracted `{ frame, quality }` and pushed to `SegmentationStateMachine`, discarding `frame` instead of emitting pose/left-hand/right-hand landmarks or live `IDLE`/`SIGNING` movement state.

3. **Silent `requestAnimationFrame` Loop Death & Timestamp Risk (`recognizer.ts` & `landmarks.ts`):**
   - `recognizer.ts` ran `this.tick()` without `try/catch` or `onError` listener (so any transient frame/MediaPipe error killed the RAF loop permanently) and gated on `video.currentTime === this.lastVideoTime` while not enforcing monotonic `timestampMs` in `LandmarkExtractor.extract()`.

4. **Video Aspect-Ratio Cropping & Stacking Context (`frontend/src/styles.css` & `PatientKiosk.tsx`):**
   - `.camera-video` used `width: 100%; max-height: 270px; aspect-ratio: 4/3; object-fit: cover; transform: scaleX(-1);` — clamping a `583px`-wide box to `268.67px` (`2.17:1`), cropping top/bottom edges of a `4:3` webcam feed, and creating a transformed stacking context.
   - `<video>` was mounted inside `hidden={!cameraActive}` during `await video.play()` and `recognizer.start()`.

5. **Generic Camera Error Messages:**
   - Missing guard for `!navigator.mediaDevices?.getUserMedia` and unmapped `NotAllowedError` / `NotFoundError` / `NotReadableError` / `OverconstrainedError` errors.

---

## 3. Files Inspected & Modified

**Inspected (read-only where not modified):**
- `frontend/src/pages/PatientKiosk.tsx`, `frontend/src/styles.css`, `frontend/vite.config.ts`, `frontend/package.json`, `frontend/public/sw.js`, `frontend/src/pages/PatientKiosk.test.tsx`
- `packages/recognition/src/contract.ts`, `landmarks.ts`, `recognizer.ts`, `classifier.ts`, `segmentation.ts`, `features.ts`, `vocab.ts`, `__tests__/recognition.test.ts`

**Modified (strictly within camera/detection/visualization scope):**
1. `frontend/vite.config.ts` — Excluded `onnxruntime-web` from `optimizeDeps`; added `/ort` and `/mediapipe-wasm` dev middlewares (proper `application/wasm` & `text/javascript` headers) and `closeBundle()` static copies into `dist/ort/` and `dist/mediapipe-wasm/`.
2. `packages/recognition/src/contract.ts` — Added `FrameDetectionEvent`, `FrameListener`, `ErrorListener`, and optional `onFrame` / `onError` on `Recognizer`.
3. `packages/recognition/src/landmarks.ts` — Enforced strictly monotonic `timestampMs` (`safeTs = Math.max(Math.round(timestampMs), this.lastTimestampMs + 1)`) for MediaPipe `VIDEO` mode; exported per-hand handedness confidence scores (`leftHandConfidence`, `rightHandConfidence`); reset `lastTimestampMs` in `close()`.
4. `packages/recognition/src/recognizer.ts` — Added `onFrame` and `onError` listeners; wrapped `tick()` and `classifySegment()` with `try/catch`; removed brittle `video.currentTime === lastVideoTime` stall check while checking `video.readyState >= 2 && video.videoWidth > 0 && video.videoHeight > 0 && !video.ended`.
5. `frontend/src/pages/PatientKiosk.tsx` — Passed `wasmPaths: "/ort/"` and `wasmRoot: "/mediapipe-wasm"`; added `<div className="camera-stage">` wrapping `<video>` + `<canvas data-testid="landmark-canvas">`; implemented `drawLandmarksOverlay()` drawing real MediaPipe pose skeleton (`#38bdf8`) and 21-point left (`#22c55e`) / right (`#f59e0b`) hand skeletons with exact `object-fit: cover` + `1 - pt.x` horizontal mirror alignment and immediate `clearRect()` clearing; added throttled live telemetry chips (`Camera active`, `Left hand`, `Right hand`, `Pose`) and `"Movement detected — signing"` status; added `formatCameraError()` and unsupported-browser guard; ensured cleanup on stop/unmount.
6. `frontend/src/styles.css` — Added `.camera-stage` (`4:3` `max-width: 380px`), layered `.camera-video` (`z-index: 1`) and `.camera-overlay` (`z-index: 2`, `display: block`, `pointer-events: none`), `.camera-loading`, and `.detection-telemetry`.
7. `frontend/src/pages/PatientKiosk.test.tsx` & `packages/recognition/src/__tests__/recognition.test.ts` — Added automated tests for canvas landmark/skeleton drawing, clearing when hands leave frame, camera error states (`NotAllowedError`, `NotFoundError`, `NotReadableError`, unsupported browser), and monotonic MediaPipe timestamps.

---

## 4. Verification & Test Results

### Live Browser Test (Vite `http://localhost:5173/patient/intake` with Real Webcam + Temporary Local Session Mock)
- **Camera initialization & live preview:** Camera started cleanly; `.camera-stage` rendered at `380 × 285` (`4:3`), `<video>` `isVisible: true`.
- **MediaPipe & ONNX Runtime Web WASM loading:**
  - `GET /ort/ort-wasm-simd-threaded.jsep.wasm` -> `200 OK` (`application/wasm`)
  - `GET /ort/ort-wasm-simd-threaded.jsep.mjs?import` -> `200 OK` (`text/javascript; charset=utf-8`)
  - `GET /mediapipe-wasm/vision_wasm_internal.js` & `.wasm` -> `200 OK` (`application/wasm`)
  - `GET /models/sign_classifier_pruned_int8.onnx` -> `200 OK` (`application/octet-stream`)
  - `hand_landmarker.task` & `pose_landmarker_lite.task` -> `200 OK`
  - **Console errors:** Zero WebAssembly, ONNX Runtime, or MediaPipe errors (only benign TFLite stdout/info message `"INFO: Created TensorFlow Lite XNNPACK delegate for CPU."`).
- **Live detection & visualization:** Live `Pose: Tracked` chip and blue pose skeleton overlay rendered directly over the webcam video; `Camera active`, `Left hand: Not in view`, `Right hand: Not in view`, `Pose: Tracked` status tags updated cleanly.
- **Sign capture & ONNX inference visibility (Phase 2 fix verified live):**
  - Resolved 3 causes preventing sign identification / suggestions from appearing on screen:
    1. `packages/recognition/src/segmentation.ts`: Added 1-frame duplicate tolerance (`stillInIdle`) so high-Hz animation loops (`60Hz`+) over `30fps` webcams do not reset `activeStreak` back to zero before `SIGNING` can start, tuned `DEFAULT_SEGMENTATION_CONFIG` (`startMotionThreshold: 0.018`, `stopMotionThreshold: 0.012`, `minActiveFrames: 2`, `endHoldFrames: 6`, `minSignFrames: 6`), and exposed `getSegmentFrameCount()`.
    2. `packages/recognition/src/{contract,recognizer}.ts`: Emitted `segmentFrameCount` and `isClassifying` in `FrameDetectionEvent`.
    3. `frontend/src/pages/PatientKiosk.tsx` & `styles.css`: Fixed `onFrame`/`onQuality` overwriting `onCandidates` result status within ~33ms (`resultLockUntilRef`); wired explicit `Start sign capture (manual)` -> `Analyze captured sign now` (`manualStart()`/`manualDone()`); hid premature `"Try again"` before any segment is analyzed; kept clickable `.candidate-choice` buttons for `single`/`top2` actionable symptoms while rendering a transparent read-only `.recognition-low-confidence` model readout (`top3` probabilities) when ONNX confidence returns `decision === "retry"`.
  - **Live manual capture + INT8 ONNX verification (`http://localhost:5173/patient/intake`):** Clicking `"Start sign capture (manual)"` entered `"Movement detected — signing"` with live frame counter (`5` -> `11` -> `20 frames`), and clicking `"Analyze captured sign now"` ran `sign_classifier_pruned_int8.onnx` in browser WASM (`50` requests `200 OK`, `0` failed, `0` console/runtime errors), displaying `.recognition-low-confidence` with live ONNX probabilities (`UNKNOWN 19%`, `Dizziness 17%`, `NO-SIGN 15%`) and preserving `"Low confidence — review model readout below, retry, or use tap input."`.
- **Stop camera cleanup:** Clicking **"Stop camera"** stopped tracks, removed `<video>`/`<canvas>` from active layout, cleared overlay, and restored `"Camera is off"` with zero console/network errors.

### Automated Unit & Build Suites (Run After Final Code Edit)
- `packages/recognition` (`npm test` Vitest): **11 passed** (includes duplicate-frame `SegmentationStateMachine` resilience, end-to-end auto-segmentation + `manualDone()` inference against `sign_classifier_pruned_int8.onnx`, `LandmarkExtractor` monotonic timestamp check, and FP32/INT8 ONNX parity).
- `packages/recognition` (`npm run typecheck` & `npm run build`): **0 errors**.
- `frontend` (`npm test` Vitest): **18 passed** across 3 files (includes result-lock across `IDLE` frames, low-confidence read-only ONNX readout with `NO-SIGN`/`UNKNOWN` kept off clickable suggestion buttons, `manualStart()`/`manualDone()` + live `Capturing sign: 12 frames`, canvas landmark/skeleton rendering, stale-landmark `clearRect`, and error states).
- `frontend` (`npm run typecheck` & `npm run build`): **0 errors** (Vite bundle emits `dist/ort/` and `dist/mediapipe-wasm/` alongside `dist/models/`).

---

## 5. Remaining Limitations
- **Physical hand-in-front-of-webcam test:** In the automated browser inspection, the physical webcam was angled toward the upper head/ceiling (`Pose: Tracked` live verified; hands were not positioned in front of the lens). Two-hand and single-hand 21-point skeleton rendering, `object-fit: cover` mirror projection, confidence percentages, and stale-landmark clearing were verified with automated tests using 21-point hand frames and `Pose: Tracked` live webcam frames — please perform a quick physical hand wave in front of `http://localhost:5173/patient/intake` to visually confirm hand tracking on your camera.
- **`.task` model files still load from Google Storage CDN (`storage.googleapis.com`):** MediaPipe WASM binaries now load locally from `/mediapipe-wasm/`, while `hand_landmarker.task` and `pose_landmarker_lite.task` still fetch from `storage.googleapis.com` unless cached/mirrored locally.
