import type { InferenceSession } from 'onnxruntime-web';
import type {
  CandidatesListener,
  ErrorListener,
  FrameDetectionEvent,
  FrameListener,
  GatingThresholds,
  LandmarkFrame,
  QualityHint,
  QualityListener,
  Recognizer,
} from './contract.js';
import { buildFeatureTensor } from './features.js';
import { LandmarkExtractor, type LandmarkExtractorOptions } from './landmarks.js';
import { OnnxSignClassifier } from './classifier.js';
import { SegmentationStateMachine, type SegmentationConfig } from './segmentation.js';
import { SEQUENCE_LENGTH } from './vocab.js';

export interface SignalCareRecognizerOptions {
  modelUrl: string;
  wasmPaths?: string;
  landmarkOptions?: LandmarkExtractorOptions;
  segmentation?: Partial<SegmentationConfig>;
  gating?: Partial<GatingThresholds>;
  executionProviders?: InferenceSession.SessionOptions['executionProviders'];
  /** Minimum interval between MediaPipe detections in ms (default 33ms ~ 30Hz cap). */
  minFrameIntervalMs?: number;
  /** Minimum interval between live sliding-window Top-3 predictions in ms (default 180ms). */
  livePredictionIntervalMs?: number;
  /** Minimum frames buffered before live sliding-window Top-3 predictions start (default 12). */
  liveMinFrames?: number;
}

/**
 * In-browser ISL recognition module implementing the frozen Phase 1 contract
 * for the patient kiosk UI.
 */
export class SignalCareRecognizer implements Recognizer {
  private readonly extractor: LandmarkExtractor;
  private readonly classifier: OnnxSignClassifier;
  private readonly segmenter: SegmentationStateMachine;
  private readonly minFrameIntervalMs: number;
  private readonly livePredictionIntervalMs: number;
  private readonly liveMinFrames: number;

  private readonly qualityListeners = new Set<QualityListener>();
  private readonly candidateListeners = new Set<CandidatesListener>();
  private readonly liveListeners = new Set<CandidatesListener>();
  private readonly frameListeners = new Set<FrameListener>();
  private readonly errorListeners = new Set<ErrorListener>();

  private videoElement: HTMLVideoElement | null = null;
  private rafId: number | null = null;
  private running = false;
  private lastProcessMs = 0;
  private lastLiveInferMs = 0;
  private lastQuality: QualityHint | null = null;
  private inferInFlight = false;
  private liveWindow: LandmarkFrame[] = [];
  private pendingSegment: LandmarkFrame[] | null = null;

  constructor(options: SignalCareRecognizerOptions) {
    this.extractor = new LandmarkExtractor(options.landmarkOptions);
    this.classifier = new OnnxSignClassifier({
      modelUrl: options.modelUrl,
      ...(options.wasmPaths !== undefined ? { wasmPaths: options.wasmPaths } : {}),
      ...(options.gating !== undefined ? { gating: options.gating } : {}),
      ...(options.executionProviders !== undefined ? { executionProviders: options.executionProviders } : {}),
    });
    this.segmenter = new SegmentationStateMachine(options.segmentation);
    this.minFrameIntervalMs = options.minFrameIntervalMs ?? 33;
    this.livePredictionIntervalMs = options.livePredictionIntervalMs ?? 180;
    this.liveMinFrames = options.liveMinFrames ?? 12;
  }

  async start(videoElement: HTMLVideoElement): Promise<void> {
    if (this.running) {
      this.stop();
    }
    this.videoElement = videoElement;
    this.segmenter.reset();
    this.liveWindow = [];
    this.pendingSegment = null;
    this.lastProcessMs = 0;
    this.lastLiveInferMs = 0;
    this.lastQuality = null;

    await Promise.all([this.extractor.init(), this.classifier.init()]);

    this.running = true;
    const loop = () => {
      if (!this.running || !this.videoElement) return;
      try {
        this.tick();
      } catch (err) {
        this.emitError(err instanceof Error ? err : new Error(String(err)));
      }
      if (this.running) {
        this.rafId = requestAnimationFrame(loop);
      }
    };
    this.rafId = requestAnimationFrame(loop);
  }

  stop(): void {
    this.running = false;
    if (this.rafId !== null) {
      cancelAnimationFrame(this.rafId);
      this.rafId = null;
    }
    this.videoElement = null;
    this.segmenter.reset();
    this.liveWindow = [];
    this.pendingSegment = null;
    this.lastLiveInferMs = 0;
    this.extractor.close();
    void this.classifier.close();
  }

  onQuality(listener: QualityListener): () => void {
    this.qualityListeners.add(listener);
    return () => {
      this.qualityListeners.delete(listener);
    };
  }

  onCandidates(listener: CandidatesListener): () => void {
    this.candidateListeners.add(listener);
    return () => {
      this.candidateListeners.delete(listener);
    };
  }

  onLivePredictions(listener: CandidatesListener): () => void {
    this.liveListeners.add(listener);
    return () => {
      this.liveListeners.delete(listener);
    };
  }

  onFrame(listener: FrameListener): () => void {
    this.frameListeners.add(listener);
    return () => {
      this.frameListeners.delete(listener);
    };
  }

  onError(listener: ErrorListener): () => void {
    this.errorListeners.add(listener);
    return () => {
      this.errorListeners.delete(listener);
    };
  }

  manualStart(): void {
    this.segmenter.manualStart();
  }

  manualDone(): void {
    const segment = this.segmenter.manualDone();
    if (segment && segment.length > 0) {
      void this.classifySegment(segment);
    } else {
      this.emitCandidates([], 'retry');
    }
  }

  private tick(): void {
    const video = this.videoElement;
    if (!video || video.readyState < 2 || video.videoWidth === 0 || video.videoHeight === 0 || video.ended) return;

    const now = performance.now();
    if (now - this.lastProcessMs < this.minFrameIntervalMs) return;
    this.lastProcessMs = now;

    const extracted = this.extractor.extract(video, now);
    const { frame, quality } = extracted;
    if (quality !== this.lastQuality) {
      this.lastQuality = quality;
      for (const listener of this.qualityListeners) {
        listener(quality);
      }
    }

    this.liveWindow.push(frame);
    if (this.liveWindow.length > SEQUENCE_LENGTH) {
      this.liveWindow.shift();
    }

    const completed = this.segmenter.push(frame);
    const willClassify = Boolean(completed && completed.length > 0 && !this.inferInFlight);
    const event: FrameDetectionEvent = {
      frame,
      quality,
      segmentationState: this.segmenter.getState(),
      leftHandDetected: Boolean(frame.leftHand && frame.leftHand.length > 0),
      rightHandDetected: Boolean(frame.rightHand && frame.rightHand.length > 0),
      poseDetected: frame.pose.some((pt) => pt !== null),
      segmentFrameCount: this.segmenter.getSegmentFrameCount(),
      isClassifying: this.inferInFlight || willClassify,
      ...(extracted.leftHandConfidence !== undefined ? { leftHandConfidence: extracted.leftHandConfidence } : {}),
      ...(extracted.rightHandConfidence !== undefined ? { rightHandConfidence: extracted.rightHandConfidence } : {}),
    };
    for (const listener of this.frameListeners) {
      listener(event);
    }

    if (completed && completed.length > 0) {
      void this.classifySegment(completed);
    } else if (
      this.liveListeners.size > 0 &&
      !this.inferInFlight &&
      this.liveWindow.length >= this.liveMinFrames &&
      (this.lastLiveInferMs === 0 || now - this.lastLiveInferMs >= this.livePredictionIntervalMs) &&
      this.liveWindow.some((f) => Boolean((f.leftHand && f.leftHand.length > 0) || (f.rightHand && f.rightHand.length > 0)))
    ) {
      this.lastLiveInferMs = now;
      void this.classifyLiveWindow([...this.liveWindow]);
    }
  }

  private async classifySegment(segment: LandmarkFrame[]): Promise<void> {
    if (this.inferInFlight) {
      this.pendingSegment = segment;
      return;
    }
    this.inferInFlight = true;
    try {
      const tensor = buildFeatureTensor(segment);
      const result = await this.classifier.classify(tensor);
      this.emitCandidates(result.top3, result.decision);
    } catch (err) {
      this.emitError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      this.inferInFlight = false;
      this.drainPendingSegment();
    }
  }

  private async classifyLiveWindow(windowFrames: LandmarkFrame[]): Promise<void> {
    if (this.inferInFlight) return;
    this.inferInFlight = true;
    try {
      const tensor = buildFeatureTensor(windowFrames);
      const result = await this.classifier.classify(tensor);
      this.emitLivePredictions(result.top3, result.decision);
    } catch (err) {
      this.emitError(err instanceof Error ? err : new Error(String(err)));
    } finally {
      this.inferInFlight = false;
      this.drainPendingSegment();
    }
  }

  private drainPendingSegment(): void {
    const next = this.pendingSegment;
    if (next && next.length > 0) {
      this.pendingSegment = null;
      void this.classifySegment(next);
    }
  }

  private emitError(error: Error): void {
    for (const listener of this.errorListeners) {
      listener(error);
    }
  }

  private emitCandidates(
    top3: { sign: string; p: number }[],
    decision: 'single' | 'top2' | 'retry'
  ): void {
    for (const listener of this.candidateListeners) {
      listener(top3, decision);
    }
  }

  private emitLivePredictions(
    top3: { sign: string; p: number }[],
    decision: 'single' | 'top2' | 'retry'
  ): void {
    for (const listener of this.liveListeners) {
      listener(top3, decision);
    }
  }
}
