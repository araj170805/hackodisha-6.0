import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { describe, expect, it } from 'vitest';

import {
  LiveSignPredictor,
  formatPredictionText,
  resetPredictionUI,
  updatePredictionUI,
  type PredictionUIElements,
} from '../captureApp.js';
import type { LandmarkFrame } from '../contract.js';
import { CLASSES, SEQUENCE_LENGTH } from '../vocab.js';

function makeFakeElement(initialText = '', initialDisplay = ''): HTMLElement {
  return {
    textContent: initialText,
    style: { display: initialDisplay },
  } as unknown as HTMLElement;
}

describe('Capture UI Live Top-3 Predictions', () => {
  it('includes the live-predictions panel and elements in capture.html', () => {
    const html = readFileSync(resolve(__dirname, '../../capture.html'), 'utf-8');
    expect(html).toContain('id="live-predictions"');
    expect(html).toContain('id="pred-1"');
    expect(html).toContain('id="pred-2"');
    expect(html).toContain('id="pred-3"');
    expect(html).toContain('id="confidence-gate"');
    expect(html).toContain('1. Waiting for data... (0.0%)');
    expect(html).toContain('Low Confidence: Please Retry');
  });

  it('formats top-3 predictions and toggles the confidence gate accurately', () => {
    const elements: PredictionUIElements = {
      pred1: makeFakeElement(),
      pred2: makeFakeElement(),
      pred3: makeFakeElement(),
      confidenceGate: makeFakeElement('', 'none'),
    };

    expect(formatPredictionText(1, { sign: 'PAIN', p: 0.8764 })).toBe('1. PAIN (87.6%)');
    expect(formatPredictionText(2, undefined)).toBe('2. --- (0.0%)');

    updatePredictionUI(
      elements,
      [
        { sign: 'PAIN', p: 0.882 },
        { sign: 'CHEST', p: 0.051 },
        { sign: 'HEAD', p: 0.023 },
      ],
      'single'
    );
    expect(elements.pred1?.textContent).toBe('1. PAIN (88.2%)');
    expect(elements.pred2?.textContent).toBe('2. CHEST (5.1%)');
    expect(elements.pred3?.textContent).toBe('3. HEAD (2.3%)');
    expect(elements.confidenceGate?.style.display).toBe('none');

    updatePredictionUI(
      elements,
      [
        { sign: 'NO-SIGN', p: 0.412 },
        { sign: 'UNKNOWN', p: 0.25 },
        { sign: 'PAIN', p: 0.1 },
      ],
      'retry'
    );
    expect(elements.pred1?.textContent).toBe('1. NO-SIGN (41.2%)');
    expect(elements.confidenceGate?.style.display).toBe('block');

    resetPredictionUI(elements);
    expect(elements.pred1?.textContent).toBe('1. Waiting for data... (0.0%)');
    expect(elements.pred2?.textContent).toBe('2. --- (0.0%)');
    expect(elements.pred3?.textContent).toBe('3. --- (0.0%)');
    expect(elements.confidenceGate?.style.display).toBe('none');
  });

  it('runs sliding-window INT8 ONNX inference, throttles cadence, and emits Top-3 predictions', async () => {
    const sessionPath = resolve(__dirname, '../../../../takes/session_S01.json');
    const session = JSON.parse(readFileSync(sessionPath, 'utf-8')) as {
      takes: { frames: LandmarkFrame[] }[];
    };
    const sampleFrames = session.takes[0]!.frames;
    const modelPath = resolve(
      __dirname,
      '../../public/models/sign_classifier_pruned_int8.onnx'
    );

    const emitted: { top3Len: number; decision: string }[] = [];
    const predictor = new LiveSignPredictor({
      modelUrl: modelPath,
      executionProviders: ['cpu'],
      minFrames: 10,
      inferIntervalMs: 150,
      onResult: (res) => {
        emitted.push({ top3Len: res.top3.length, decision: res.decision });
      },
    });

    const ok = await predictor.init();
    expect(ok).toBe(true);
    expect(predictor.isReady()).toBe(true);

    // Before minFrames, no inference triggers
    for (let i = 0; i < 9; i++) {
      const pending = predictor.pushFrame(sampleFrames[i % sampleFrames.length]!, i * 33);
      expect(pending).toBeNull();
    }
    expect(predictor.getBufferLength()).toBe(9);

    // Frame 10 triggers first inference
    const firstResult = await predictor.pushFrame(sampleFrames[9 % sampleFrames.length]!, 330);
    expect(firstResult).not.toBeNull();
    expect(firstResult!.top3).toHaveLength(3);
    for (const cand of firstResult!.top3) {
      expect(CLASSES).toContain(cand.sign);
      expect(cand.p).toBeGreaterThanOrEqual(0);
      expect(cand.p).toBeLessThanOrEqual(1);
    }

    // Immediate frame within 150ms throttle is skipped
    expect(predictor.pushFrame(sampleFrames[10 % sampleFrames.length]!, 380)).toBeNull();

    // Frame past throttle triggers another inference and caps sliding window at SEQUENCE_LENGTH
    for (let i = 11; i < 40; i++) {
      const p = predictor.pushFrame(sampleFrames[i % sampleFrames.length]!, 400 + i * 20);
      if (p) await p;
    }
    expect(predictor.getBufferLength()).toBe(SEQUENCE_LENGTH);
    expect(emitted.length).toBeGreaterThanOrEqual(2);

    await predictor.close();
    expect(predictor.isReady()).toBe(false);
  });
});
