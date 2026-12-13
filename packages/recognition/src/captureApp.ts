import { LandmarkCaptureTool } from './capture.js';
import { OnnxSignClassifier, type ClassificationResult } from './classifier.js';
import type {
  Candidate,
  Decision,
  LandmarkFrame,
  Point3D,
  SignerFluency,
  SignerSource,
} from './contract.js';
import { buildFeatureTensor } from './features.js';
import { CLASSES, SEQUENCE_LENGTH } from './vocab.js';

export const DEFAULT_CAPTURE_MODEL_URL = '/models/sign_classifier_pruned_int8.onnx';
export const LIVE_MIN_INFER_FRAMES = 15;
export const LIVE_INFER_INTERVAL_MS = 150;

export interface PredictionUIElements {
  pred1: HTMLElement | null;
  pred2: HTMLElement | null;
  pred3: HTMLElement | null;
  confidenceGate: HTMLElement | null;
}

export function formatPredictionText(rank: number, candidate?: Candidate): string {
  if (!candidate) {
    return `${rank}. --- (0.0%)`;
  }
  return `${rank}. ${candidate.sign} (${(candidate.p * 100).toFixed(1)}%)`;
}

export function updatePredictionUI(
  elements: PredictionUIElements,
  top3: readonly Candidate[],
  decision: Decision
): void {
  if (elements.pred1) {
    elements.pred1.textContent = top3[0]
      ? formatPredictionText(1, top3[0])
      : '1. Waiting for data... (0.0%)';
  }
  if (elements.pred2) {
    elements.pred2.textContent = formatPredictionText(2, top3[1]);
  }
  if (elements.pred3) {
    elements.pred3.textContent = formatPredictionText(3, top3[2]);
  }
  if (elements.confidenceGate) {
    elements.confidenceGate.style.display = decision === 'retry' ? 'block' : 'none';
  }
}

export function resetPredictionUI(elements: PredictionUIElements): void {
  if (elements.pred1) {
    elements.pred1.textContent = '1. Waiting for data... (0.0%)';
  }
  if (elements.pred2) {
    elements.pred2.textContent = '2. --- (0.0%)';
  }
  if (elements.pred3) {
    elements.pred3.textContent = '3. --- (0.0%)';
  }
  if (elements.confidenceGate) {
    elements.confidenceGate.style.display = 'none';
  }
}

export interface LiveSignPredictorOptions {
  modelUrl?: string;
  minFrames?: number;
  windowSize?: number;
  inferIntervalMs?: number;
  executionProviders?: ConstructorParameters<typeof OnnxSignClassifier>[0]['executionProviders'];
  onResult?: (result: ClassificationResult) => void;
  onError?: (error: Error) => void;
}

/**
 * Maintains a rolling landmark frame window and throttles asynchronous ONNX
 * inference so the capture UI can display live Top-3 predictions without blocking RAF.
 */
export class LiveSignPredictor {
  private readonly classifier: OnnxSignClassifier;
  private readonly minFrames: number;
  private readonly windowSize: number;
  private readonly inferIntervalMs: number;
  private readonly onResult: ((result: ClassificationResult) => void) | undefined;
  private readonly onError: ((error: Error) => void) | undefined;

  private frameWindow: LandmarkFrame[] = [];
  private initPromise: Promise<void> | null = null;
  private ready = false;
  private disposed = false;
  private inferInFlight = false;
  private lastInferMs = 0;

  constructor(options: LiveSignPredictorOptions = {}) {
    this.classifier = new OnnxSignClassifier({
      modelUrl: options.modelUrl ?? DEFAULT_CAPTURE_MODEL_URL,
      ...(options.executionProviders !== undefined
        ? { executionProviders: options.executionProviders }
        : {}),
    });
    this.minFrames = options.minFrames ?? LIVE_MIN_INFER_FRAMES;
    this.windowSize = options.windowSize ?? SEQUENCE_LENGTH;
    this.inferIntervalMs = options.inferIntervalMs ?? LIVE_INFER_INTERVAL_MS;
    this.onResult = options.onResult;
    this.onError = options.onError;
  }

  async init(): Promise<boolean> {
    if (this.disposed) return false;
    if (this.ready) return true;
    if (!this.initPromise) {
      this.initPromise = this.classifier
        .init()
        .then(() => {
          if (!this.disposed) {
            this.ready = true;
          }
        })
        .catch((err) => {
          this.initPromise = null;
          const error = err instanceof Error ? err : new Error(String(err));
          this.onError?.(error);
          throw error;
        });
    }
    try {
      await this.initPromise;
      return this.ready;
    } catch {
      return false;
    }
  }

  isReady(): boolean {
    return this.ready;
  }

  getBufferLength(): number {
    return this.frameWindow.length;
  }

  reset(): void {
    this.frameWindow = [];
    this.lastInferMs = 0;
  }

  pushFrame(
    frame: LandmarkFrame,
    nowMs: number = performance.now()
  ): Promise<ClassificationResult | null> | null {
    if (this.disposed) return null;
    this.frameWindow.push(frame);
    if (this.frameWindow.length > this.windowSize) {
      this.frameWindow.shift();
    }

    if (!this.ready || this.inferInFlight || this.frameWindow.length < this.minFrames) {
      return null;
    }
    if (this.lastInferMs > 0 && nowMs - this.lastInferMs < this.inferIntervalMs) {
      return null;
    }

    const snapshot = [...this.frameWindow];
    this.inferInFlight = true;
    this.lastInferMs = nowMs;

    return this.runInference(snapshot);
  }

  private async runInference(frames: LandmarkFrame[]): Promise<ClassificationResult | null> {
    try {
      const tensor = buildFeatureTensor(frames, this.windowSize);
      const result = await this.classifier.classify(tensor);
      if (!this.disposed) {
        this.onResult?.(result);
      }
      return result;
    } catch (err) {
      if (!this.disposed) {
        this.onError?.(err instanceof Error ? err : new Error(String(err)));
      }
      return null;
    } finally {
      this.inferInFlight = false;
    }
  }

  async close(): Promise<void> {
    this.disposed = true;
    this.ready = false;
    this.frameWindow = [];
    try {
      await this.initPromise;
    } catch {
      // Ignore pending init failure during teardown
    }
    await this.classifier.close();
  }
}

export function mountCaptureApp(): void {
  const videoEl = document.getElementById('camera') as HTMLVideoElement;
  const overlayCanvas = document.getElementById('overlay') as HTMLCanvasElement;
  const ctx = overlayCanvas.getContext('2d')!;
  const signSelect = document.getElementById('signLabel') as HTMLSelectElement;
  const signerInput = document.getElementById('signerId') as HTMLInputElement;
  const dominantHandSelect = document.getElementById('dominantHand') as HTMLSelectElement;
  const sourceSelect = document.getElementById('source') as HTMLSelectElement;
  const fluencySelect = document.getElementById('fluency') as HTMLSelectElement;
  const lightingSelect = document.getElementById('lighting') as HTMLSelectElement;
  const consentCheckbox = document.getElementById('consent') as HTMLInputElement;
  const statusEl = document.getElementById('status') as HTMLElement;
  const takeListEl = document.getElementById('takeList') as HTMLElement;

  const predictionElements: PredictionUIElements = {
    pred1: document.getElementById('pred-1'),
    pred2: document.getElementById('pred-2'),
    pred3: document.getElementById('pred-3'),
    confidenceGate: document.getElementById('confidence-gate'),
  };

  for (const cls of CLASSES) {
    const opt = document.createElement('option');
    opt.value = cls;
    opt.textContent = cls;
    signSelect.appendChild(opt);
  }

  const tool = new LandmarkCaptureTool();
  const predictor = new LiveSignPredictor({
    onResult: (result) => {
      updatePredictionUI(predictionElements, result.top3, result.decision);
    },
    onError: (err) => {
      console.error('Live AI prediction error:', err);
      if (predictionElements.pred1 && !predictor.isReady()) {
        predictionElements.pred1.textContent = '1. AI model unavailable (0.0%)';
      }
    },
  });
  let stream: MediaStream | null = null;

  function drawPoints(points: (Point3D | null)[] | null, color: string): void {
    if (!points) return;
    ctx.fillStyle = color;
    for (const pt of points) {
      if (!pt) continue;
      ctx.beginPath();
      ctx.arc(pt.x * overlayCanvas.width, pt.y * overlayCanvas.height, 4, 0, Math.PI * 2);
      ctx.fill();
    }
  }

  function renderSkeletonOnly(frame: LandmarkFrame): void {
    ctx.clearRect(0, 0, overlayCanvas.width, overlayCanvas.height);
    drawPoints(frame.pose, '#38bdf8');
    drawPoints(frame.leftHand, '#22c55e');
    drawPoints(frame.rightHand, '#f59e0b');
  }

  function renderTakes(): void {
    const takes = tool.getTakes();
    takeListEl.innerHTML = '';
    for (const take of takes) {
      const row = document.createElement('div');
      row.className = 'take-row';
      row.textContent = `${take.metadata.signerId} | ${take.metadata.signLabel} | ${take.frames.length} frames (${take.metadata.fpsEstimate} fps) `;
      const delBtn = document.createElement('button');
      delBtn.textContent = 'Discard';
      delBtn.onclick = () => {
        tool.discardTake(take.metadata.takeId);
        renderTakes();
      };
      row.appendChild(delBtn);
      takeListEl.appendChild(row);
    }
  }

  tool.onFrameCallback = (frame, quality, recording) => {
    renderSkeletonOnly(frame);
    statusEl.textContent = `Quality: ${quality} | Recording: ${recording ? 'YES' : 'NO'} | Recorded takes: ${tool.getTakes().length}`;
    void predictor.pushFrame(frame);
  };

  document.getElementById('btnCamera')!.addEventListener('click', async () => {
    stream?.getTracks().forEach((t) => t.stop());
    stream = await navigator.mediaDevices.getUserMedia({ video: { width: 640, height: 480 }, audio: false });
    videoEl.srcObject = stream;
    await videoEl.play();
    overlayCanvas.width = videoEl.videoWidth || 640;
    overlayCanvas.height = videoEl.videoHeight || 480;
    predictor.reset();
    resetPredictionUI(predictionElements);
    await Promise.all([tool.startPreview(videoEl), predictor.init()]);
  });

  document.getElementById('btnRecordStart')!.addEventListener('click', () => {
    tool.startTake({
      signerId: signerInput.value,
      signLabel: signSelect.value,
      dominantHand: dominantHandSelect.value as 'left' | 'right' | 'ambidextrous',
      source: sourceSelect.value as SignerSource,
      fluency: fluencySelect.value as SignerFluency,
      lighting: lightingSelect.value as 'bright' | 'normal' | 'low',
      consentConfirmed: consentCheckbox.checked,
    });
  });

  document.getElementById('btnRecordStop')!.addEventListener('click', () => {
    tool.stopTake();
    renderTakes();
  });

  function downloadJson(filename: string, content: string): void {
    const blob = new Blob([content], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  document.getElementById('btnExport')!.addEventListener('click', () => {
    downloadJson(`signalcare-landmarks-${Date.now()}.json`, tool.exportJSON(true));
  });

  document.getElementById('btnExportPerTakeQA')!.addEventListener('click', () => {
    for (const item of tool.exportPerTakeQA()) {
      downloadJson(item.filename, JSON.stringify(item.payload));
    }
  });

  window.addEventListener('beforeunload', () => {
    tool.stopPreview();
    void predictor.close();
    stream?.getTracks().forEach((t) => t.stop());
  });
}

if (typeof document !== 'undefined' && document.getElementById('camera')) {
  mountCaptureApp();
}
