import { describe, expect, it } from 'vitest';
import { existsSync, readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import * as ort from 'onnxruntime-web';

import {
  applyConfidenceGate,
  assessFrameQuality,
  buildFeatureTensor,
  CLASSES,
  FEATURE_DIM,
  LandmarkCaptureTool,
  normalizeFrame,
  SegmentationStateMachine,
  SEQUENCE_LENGTH,
  SignalCareRecognizer,
  softmax,
  validateCaptureExport,
  type LandmarkFrame,
} from '../index.js';

function makeFrame(
  tMs: number,
  handOffset = 0,
  luma = 120,
  includeHand = true
): LandmarkFrame {
  const pose = [
    { x: 0.5, y: 0.35, z: 0.0 },
    { x: 0.65, y: 0.5, z: 0.0 },
    { x: 0.35, y: 0.5, z: 0.0 },
    { x: 0.7, y: 0.65, z: 0.0 },
    { x: 0.3, y: 0.65, z: 0.0 },
    { x: 0.65, y: 0.75, z: 0.0 },
    { x: 0.35 + handOffset, y: 0.55 + handOffset, z: 0.0 },
  ];
  const rightHand = includeHand
    ? Array.from({ length: 21 }, (_, i) => ({
        x: 0.35 + handOffset + i * 0.002,
        y: 0.55 + handOffset - i * 0.002,
        z: -0.01,
      }))
    : null;
  return { tMs, pose, leftHand: null, rightHand, luma };
}

describe('Python <-> TypeScript Feature Parity', () => {
  it('matches Python build_feature_tensor within 1e-5', () => {
    const fixturePath = resolve(__dirname, '../../../../shared/feature_parity_fixture.json');
    if (!existsSync(fixturePath)) {
      throw new Error(`Missing parity fixture at ${fixturePath}`);
    }
    const fixture = JSON.parse(readFileSync(fixturePath, 'utf-8')) as {
      frames: LandmarkFrame[];
      expectedShape: number[];
      expectedFlat: number[];
    };

    const actual = buildFeatureTensor(fixture.frames);
    expect(actual.length).toBe(SEQUENCE_LENGTH * FEATURE_DIM);
    expect(actual.length).toBe(fixture.expectedFlat.length);

    let maxDiff = 0;
    for (let i = 0; i < actual.length; i++) {
      const diff = Math.abs(actual[i]! - fixture.expectedFlat[i]!);
      if (diff > maxDiff) maxDiff = diff;
    }
    expect(maxDiff).toBeLessThan(1e-5);
  });

  it('normalizes translation and scale identically', () => {
    const f1 = normalizeFrame(makeFrame(0, 0.05));
    const f2 = normalizeFrame({
      tMs: 0,
      pose: [
        { x: 0.4, y: 0.425, z: 0 },
        { x: 0.475, y: 0.5, z: 0 },
        { x: 0.325, y: 0.5, z: 0 },
        { x: 0.5, y: 0.575, z: 0 },
        { x: 0.3, y: 0.575, z: 0 },
        { x: 0.475, y: 0.625, z: 0 },
        { x: 0.35, y: 0.55, z: 0 },
      ],
      leftHand: null,
      rightHand: Array.from({ length: 21 }, (_, i) => ({
        x: 0.35 + i * 0.001,
        y: 0.55 - i * 0.001,
        z: -0.005,
      })),
    });
    for (let i = 0; i < f1.length; i++) {
      expect(Math.abs(f1[i]! - f2[i]!)).toBeLessThan(1e-5);
    }
  });
});

describe('Quality Assessment & Confidence Gating', () => {
  it('flags too_dark, hands_out_of_frame, and ok accurately', () => {
    expect(assessFrameQuality(makeFrame(0, 0, 20, true))).toBe('too_dark');
    expect(assessFrameQuality(makeFrame(0, 0, 120, false))).toBe('hands_out_of_frame');
    expect(assessFrameQuality(makeFrame(0, 0, 120, true))).toBe('ok');
  });

  it('enforces 0.85 / 0.20 margin / 0.60 confidence gating rules', () => {
    const probsSingle = new Float32Array(CLASSES.length).fill(0.002);
    probsSingle[0] = 0.88;
    probsSingle[1] = 0.05;
    expect(applyConfidenceGate(probsSingle).decision).toBe('single');

    const probsTightMargin = new Float32Array(CLASSES.length).fill(0.001);
    probsTightMargin[0] = 0.86;
    probsTightMargin[1] = 0.70;
    expect(applyConfidenceGate(probsTightMargin).decision).toBe('top2');

    const probsTop2 = new Float32Array(CLASSES.length).fill(0.005);
    probsTop2[0] = 0.68;
    probsTop2[1] = 0.20;
    expect(applyConfidenceGate(probsTop2).decision).toBe('top2');

    const probsRetry = new Float32Array(CLASSES.length).fill(0.02);
    probsRetry[0] = 0.45;
    expect(applyConfidenceGate(probsRetry).decision).toBe('retry');

    const probsNoSign = new Float32Array(CLASSES.length).fill(0.001);
    probsNoSign[CLASSES.indexOf('NO-SIGN')] = 0.96;
    expect(applyConfidenceGate(probsNoSign).decision).toBe('retry');
  });
});

describe('Segmentation State Machine (IDLE -> SIGNING -> COMPLETE)', () => {
  it('segments automatic motion burst and resets to IDLE', () => {
    const sm = new SegmentationStateMachine({
      minActiveFrames: 2,
      endHoldFrames: 4,
      minSignFrames: 5,
    });
    expect(sm.getState()).toBe('IDLE');

    // Still frames stay IDLE
    for (let i = 0; i < 4; i++) {
      expect(sm.push(makeFrame(i * 33, 0))).toBeNull();
      expect(sm.getState()).toBe('IDLE');
    }

    // Active motion enters SIGNING
    for (let i = 0; i < 6; i++) {
      expect(sm.push(makeFrame((4 + i) * 33, i * 0.04))).toBeNull();
    }
    expect(sm.getState()).toBe('SIGNING');

    // Hold still to COMPLETE
    let completed: LandmarkFrame[] | null = null;
    for (let i = 0; i < 5; i++) {
      const res = sm.push(makeFrame((10 + i) * 33, 0.2));
      if (res) completed = res;
    }
    expect(completed).not.toBeNull();
    expect(completed!.length).toBeGreaterThanOrEqual(5);
    expect(sm.getState()).toBe('IDLE');
  });

  it('supports manualStart() and manualDone()', () => {
    const sm = new SegmentationStateMachine();
    sm.manualStart();
    expect(sm.getState()).toBe('SIGNING');
    sm.push(makeFrame(0, 0));
    sm.push(makeFrame(33, 0.05));
    const seg = sm.manualDone();
    expect(seg).not.toBeNull();
    expect(seg!.length).toBe(2);
    expect(sm.getState()).toBe('IDLE');
  });
});

describe('Landmark Capture Tool Export', () => {
  it('enforces consent and exports strictly landmarks-only JSON (plus per-take QA format)', () => {
    const tool = new LandmarkCaptureTool();
    expect(() =>
      tool.startTake({
        signerId: 'S01',
        signLabel: 'WEAKNESS',
        consentConfirmed: false,
      })
    ).toThrow(/consent/i);

    const parsed = JSON.parse(tool.exportJSON()) as Record<string, unknown>;
    expect(validateCaptureExport(parsed).valid).toBe(true);
    expect(JSON.stringify(parsed)).not.toMatch(/videoBlob|data:image|base64/i);
    expect(CLASSES).toContain('WEAKNESS');
    expect(CLASSES).toContain('BLOOD-PRESSURE');
    expect(tool.exportPerTakeQA()).toEqual([]);
  });
});

describe('ONNX Runtime Web Inference Parity', () => {
  it('loads and runs baseline FP32, pruned FP32, and pruned INT8 ONNX models', async () => {
    const models = [
      'sign_classifier_fp32.onnx',
      'sign_classifier_pruned_fp32.onnx',
      'sign_classifier_pruned_int8.onnx',
    ];
    for (const file of models) {
      const modelPath = resolve(__dirname, '../../../../artifacts/models', file);
      if (!existsSync(modelPath)) {
        throw new Error(`Missing exported ONNX model at ${modelPath}`);
      }
      const session = await ort.InferenceSession.create(modelPath, {
        executionProviders: ['cpu'],
      });
      const dummy = new Float32Array(SEQUENCE_LENGTH * FEATURE_DIM).fill(0.05);
      const input = new ort.Tensor('float32', dummy, [1, SEQUENCE_LENGTH, FEATURE_DIM]);
      const out = await session.run({ [session.inputNames[0]!]: input });
      const logits = out[session.outputNames[0]!]!.data as Float32Array;
      const probs = softmax(logits);
      expect(probs.length).toBe(CLASSES.length);
      const sum = probs.reduce((a, b) => a + b, 0);
      expect(Math.abs(sum - 1.0)).toBeLessThan(1e-4);
      await session.release();
    }
  });
});

describe('LandmarkExtractor Timestamp Monotonicity & Recognizer Frame/Error Listeners', () => {
  it('guarantees strictly monotonic timestamps passed to MediaPipe detectForVideo', async () => {
    const { LandmarkExtractor } = await import('../landmarks.js');
    const seenTs: number[] = [];
    const ext = new LandmarkExtractor() as unknown as {
      handLandmarker: { detectForVideo: (_v: unknown, ts: number) => { landmarks: unknown[]; handedness: unknown[] }; close: () => void };
      poseLandmarker: { detectForVideo: (_v: unknown, ts: number) => { landmarks: unknown[] }; close: () => void };
      extract: (v: unknown, ts: number) => { frame: { tMs: number } };
      close: () => void;
    };
    ext.handLandmarker = {
      detectForVideo: (_v, ts) => { seenTs.push(ts); return { landmarks: [], handedness: [] }; },
      close: () => {},
    };
    ext.poseLandmarker = {
      detectForVideo: () => ({ landmarks: [] }),
      close: () => {},
    };

    const dummyVideo = {} as HTMLVideoElement;
    ext.extract(dummyVideo, 100);
    ext.extract(dummyVideo, 100);
    ext.extract(dummyVideo, 95);
    expect(seenTs).toEqual([100, 101, 102]);
    ext.close();
  });

  it('tolerates duplicate 60Hz camera frames when entering SIGNING and reports segmentFrameCount', () => {
    const sm = new SegmentationStateMachine();
    let t = 0;
    const offsets = [0, 0.03, 0.03, 0.06, 0.06, 0.09, 0.09, 0.12, 0.12, 0.15];
    for (const off of offsets) {
      sm.push(makeFrame((t += 16), off));
    }
    expect(sm.getState()).toBe('SIGNING');
    expect(sm.getSegmentFrameCount()).toBeGreaterThan(0);

    let completed: LandmarkFrame[] | null = null;
    for (let i = 0; i < 8; i++) {
      const seg = sm.push(makeFrame((t += 33), 0.15));
      if (seg) completed = seg;
    }
    expect(completed).not.toBeNull();
    expect(completed!.length).toBeGreaterThanOrEqual(5);
    expect(sm.getState()).toBe('IDLE');
  });

  it('ignores z-depth jitter / single-hand blink when detecting stillness and supports IDLE manualDone fallback', () => {
    const sm = new SegmentationStateMachine();
    let t = 0;
    // Enter SIGNING with moving 2D hands
    for (let i = 0; i < 6; i++) {
      sm.push(makeFrame((t += 33), i * 0.04));
    }
    expect(sm.getState()).toBe('SIGNING');

    // Hold X/Y still while z-depth jitters strongly and hand drops out for 1 frame
    let completed: LandmarkFrame[] | null = null;
    for (let i = 0; i < 5; i++) {
      const f = makeFrame((t += 33), 0.2, 120, i !== 2);
      if (f.rightHand) {
        for (const pt of f.rightHand) pt.z = i % 2 === 0 ? -0.05 : 0.05;
      }
      const seg = sm.push(f);
      if (seg) completed = seg;
    }
    expect(completed).not.toBeNull();
    expect(sm.getState()).toBe('IDLE');

    // Moving hands slightly in IDLE populates recentHandFrames so manualDone() captures them
    for (let i = 0; i < 6; i++) {
      sm.push(makeFrame((t += 33), 0.005 * i));
    }
    expect(sm.getState()).toBe('IDLE');
    const recent = sm.manualDone();
    expect(recent).not.toBeNull();
    expect(recent!.length).toBe(6);
  });

  it('runs end-to-end auto-segmentation, live predictions, and manualDone classification against real pruned INT8 ONNX', async () => {
    const modelPath = resolve(__dirname, '../../../../artifacts/models/sign_classifier_pruned_int8.onnx');
    const recognizer = new SignalCareRecognizer({
      modelUrl: modelPath,
      executionProviders: ['cpu'],
      minFrameIntervalMs: 0,
      liveMinFrames: 5,
      livePredictionIntervalMs: 0,
    });

    let frameIndex = 0;
    const trajectory = [
      0, 0, 0.03, 0.06, 0.09, 0.12, 0.15, 0.18,
      0.18, 0.18, 0.18, 0.18, 0.18, 0.18, 0.18,
    ];
    const priv = recognizer as unknown as {
      extractor: { extract: (_v: unknown, ts: number) => { frame: LandmarkFrame; quality: 'ok' }; close: () => void };
      classifier: { init: () => Promise<void> };
      videoElement: HTMLVideoElement | null;
      tick: () => void;
    };
    await priv.classifier.init();
    priv.extractor = {
      extract: (_v, ts) => {
        const offset = trajectory[Math.min(frameIndex, trajectory.length - 1)]!;
        frameIndex += 1;
        return { frame: makeFrame(ts, offset), quality: 'ok' };
      },
      close: () => {},
    };
    priv.videoElement = { readyState: 4, videoWidth: 640, videoHeight: 480, ended: false } as HTMLVideoElement;

    const events: { state: string; count: number | undefined }[] = [];
    const results: { top3: { sign: string; p: number }[]; decision: string }[] = [];
    const liveResults: { top3: { sign: string; p: number }[]; decision: string }[] = [];
    recognizer.onFrame((ev) => events.push({ state: ev.segmentationState, count: ev.segmentFrameCount }));
    recognizer.onCandidates((top3, decision) => results.push({ top3, decision }));
    recognizer.onLivePredictions((top3, decision) => liveResults.push({ top3, decision }));

    for (let i = 0; i < trajectory.length; i++) {
      priv.tick();
      await new Promise((r) => setTimeout(r, 5));
    }
    // Wait for async ONNX classification Promise to resolve
    await new Promise((r) => setTimeout(r, 80));

    expect(liveResults.length).toBeGreaterThanOrEqual(1);
    expect(liveResults[0]!.top3.length).toBe(3);
    expect(events.some((e) => e.state === 'SIGNING' && (e.count ?? 0) > 0)).toBe(true);
    expect(results.length).toBeGreaterThanOrEqual(1);
    const autoRes = results[0]!;
    expect(autoRes.top3.length).toBe(3);
    for (const c of autoRes.top3) {
      expect(CLASSES).toContain(c.sign);
      expect(Number.isFinite(c.p)).toBe(true);
      expect(c.p).toBeGreaterThanOrEqual(0);
      expect(c.p).toBeLessThanOrEqual(1);
    }

    // Manual trigger test
    recognizer.manualStart();
    for (let i = 0; i < 6; i++) priv.tick();
    recognizer.manualDone();
    await new Promise((r) => setTimeout(r, 80));

    expect(results.length).toBeGreaterThanOrEqual(2);
    expect(results[1]!.top3.length).toBe(3);
    recognizer.stop();
  });
});
