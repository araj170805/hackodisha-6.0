import {
  FilesetResolver,
  HandLandmarker,
  PoseLandmarker,
  type NormalizedLandmark,
} from '@mediapipe/tasks-vision';
import type { LandmarkFrame, Point3D, QualityHint } from './contract.js';
import { NUM_HAND_LANDMARKS, POSE_LANDMARK_INDICES } from './vocab.js';

export interface LandmarkExtractorOptions {
  wasmRoot?: string;
  handModelPath?: string;
  poseModelPath?: string;
  delegate?: 'GPU' | 'CPU';
  minHandDetectionConfidence?: number;
  minPoseDetectionConfidence?: number;
  darkLumaThreshold?: number;
}

const DEFAULT_WASM_ROOT =
  'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.18/wasm';
const DEFAULT_HAND_MODEL =
  'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';
const DEFAULT_POSE_MODEL =
  'https://storage.googleapis.com/mediapipe-models/pose_landmarker/pose_landmarker_lite/float16/1/pose_landmarker_lite.task';

const FRAME_MARGIN = 0.025;
const DEFAULT_DARK_LUMA_THRESHOLD = 42;

function toPoint3D(lm: NormalizedLandmark | undefined): Point3D | null {
  if (!lm) return null;
  return { x: lm.x, y: lm.y, z: lm.z };
}

function mapHandPoints(landmarks: NormalizedLandmark[] | undefined): Point3D[] | null {
  if (!landmarks || landmarks.length === 0) return null;
  const pts: Point3D[] = [];
  for (let i = 0; i < Math.min(landmarks.length, NUM_HAND_LANDMARKS); i++) {
    const lm = landmarks[i];
    if (lm) pts.push({ x: lm.x, y: lm.y, z: lm.z });
  }
  return pts.length === NUM_HAND_LANDMARKS ? pts : null;
}

function isHandInBounds(hand: Point3D[] | null): boolean {
  if (!hand || hand.length === 0) return false;
  let inBounds = 0;
  for (const pt of hand) {
    if (
      pt.x >= FRAME_MARGIN &&
      pt.x <= 1 - FRAME_MARGIN &&
      pt.y >= FRAME_MARGIN &&
      pt.y <= 1 - FRAME_MARGIN
    ) {
      inBounds += 1;
    }
  }
  return inBounds >= Math.ceil(hand.length * 0.75);
}

/**
 * Pure frame quality check returning 'too_dark' | 'hands_out_of_frame' | 'ok'.
 */
export function assessFrameQuality(
  frame: LandmarkFrame,
  darkLumaThreshold: number = DEFAULT_DARK_LUMA_THRESHOLD
): QualityHint {
  if (frame.luma !== undefined && frame.luma < darkLumaThreshold) {
    return 'too_dark';
  }
  const leftOk = isHandInBounds(frame.leftHand);
  const rightOk = isHandInBounds(frame.rightHand);
  if (!leftOk && !rightOk) {
    return 'hands_out_of_frame';
  }
  return 'ok';
}

/**
 * Extracts MediaPipe Pose (7 upper-body landmarks) and Hand (left/right 21 landmarks each).
 * Computes transient mean luma on a tiny 32x24 offscreen scratch canvas without retaining frames.
 */
export class LandmarkExtractor {
  private handLandmarker: HandLandmarker | null = null;
  private poseLandmarker: PoseLandmarker | null = null;
  private lumaCanvas: HTMLCanvasElement | null = null;
  private lumaCtx: CanvasRenderingContext2D | null = null;
  private lastTimestampMs = 0;
  private readonly options: Required<LandmarkExtractorOptions>;

  constructor(options: LandmarkExtractorOptions = {}) {
    this.options = {
      wasmRoot: options.wasmRoot ?? DEFAULT_WASM_ROOT,
      handModelPath: options.handModelPath ?? DEFAULT_HAND_MODEL,
      poseModelPath: options.poseModelPath ?? DEFAULT_POSE_MODEL,
      delegate: options.delegate ?? 'CPU',
      minHandDetectionConfidence: options.minHandDetectionConfidence ?? 0.5,
      minPoseDetectionConfidence: options.minPoseDetectionConfidence ?? 0.5,
      darkLumaThreshold: options.darkLumaThreshold ?? DEFAULT_DARK_LUMA_THRESHOLD,
    };
  }

  async init(): Promise<void> {
    if (this.handLandmarker && this.poseLandmarker) return;

    const vision = await FilesetResolver.forVisionTasks(this.options.wasmRoot);
    const [hand, pose] = await Promise.all([
      HandLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: this.options.handModelPath,
          delegate: this.options.delegate,
        },
        runningMode: 'VIDEO',
        numHands: 2,
        minHandDetectionConfidence: this.options.minHandDetectionConfidence,
        minHandPresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      }),
      PoseLandmarker.createFromOptions(vision, {
        baseOptions: {
          modelAssetPath: this.options.poseModelPath,
          delegate: this.options.delegate,
        },
        runningMode: 'VIDEO',
        numPoses: 1,
        minPoseDetectionConfidence: this.options.minPoseDetectionConfidence,
        minPosePresenceConfidence: 0.5,
        minTrackingConfidence: 0.5,
      }),
    ]);

    this.handLandmarker = hand;
    this.poseLandmarker = pose;

    if (typeof document !== 'undefined') {
      this.lumaCanvas = document.createElement('canvas');
      this.lumaCanvas.width = 32;
      this.lumaCanvas.height = 24;
      this.lumaCtx = this.lumaCanvas.getContext('2d', { willReadFrequently: true });
    }
  }

  private sampleLuma(video: HTMLVideoElement): number | undefined {
    if (!this.lumaCtx || !this.lumaCanvas || video.videoWidth === 0 || video.videoHeight === 0) {
      return undefined;
    }
    this.lumaCtx.drawImage(video, 0, 0, 32, 24);
    const pixels = this.lumaCtx.getImageData(0, 0, 32, 24).data;
    let sum = 0;
    const count = pixels.length / 4;
    for (let i = 0; i < pixels.length; i += 4) {
      sum += 0.299 * pixels[i]! + 0.587 * pixels[i + 1]! + 0.114 * pixels[i + 2]!;
    }
    return count > 0 ? sum / count : undefined;
  }

  extract(video: HTMLVideoElement, timestampMs: number): {
    frame: LandmarkFrame;
    quality: QualityHint;
    extractMs: number;
    leftHandConfidence?: number;
    rightHandConfidence?: number;
  } {
    if (!this.handLandmarker || !this.poseLandmarker) {
      throw new Error('LandmarkExtractor.init() must be called before extract()');
    }

    // MediaPipe VIDEO mode requires strictly monotonically increasing timestamps.
    const safeTs = Math.max(Math.round(timestampMs), this.lastTimestampMs + 1);
    this.lastTimestampMs = safeTs;

    const t0 = performance.now();
    const handRes = this.handLandmarker.detectForVideo(video, safeTs);
    const poseRes = this.poseLandmarker.detectForVideo(video, safeTs);
    const luma = this.sampleLuma(video);
    const extractMs = performance.now() - t0;

    const rawPose = poseRes.landmarks[0];
    const pose: (Point3D | null)[] = POSE_LANDMARK_INDICES.map((idx) =>
      rawPose ? toPoint3D(rawPose[idx]) : null
    );

    let leftHand: Point3D[] | null = null;
    let rightHand: Point3D[] | null = null;
    let leftHandConfidence: number | undefined;
    let rightHandConfidence: number | undefined;

    for (let i = 0; i < handRes.landmarks.length; i++) {
      const pts = mapHandPoints(handRes.landmarks[i]);
      if (!pts) continue;
      const handednessInfo = handRes.handedness[i]?.[0];
      const category = handednessInfo?.categoryName?.toLowerCase();
      const score = typeof handednessInfo?.score === 'number' ? handednessInfo.score : undefined;
      if (category === 'left' && !leftHand) {
        leftHand = pts;
        leftHandConfidence = score;
      } else if (category === 'right' && !rightHand) {
        rightHand = pts;
        rightHandConfidence = score;
      } else if (!leftHand) {
        leftHand = pts;
        leftHandConfidence = score;
      } else if (!rightHand) {
        rightHand = pts;
        rightHandConfidence = score;
      }
    }

    const frame: LandmarkFrame = {
      tMs: safeTs,
      pose,
      leftHand,
      rightHand,
      ...(luma !== undefined ? { luma } : {}),
    };
    const quality = assessFrameQuality(frame, this.options.darkLumaThreshold);
    return {
      frame,
      quality,
      extractMs,
      ...(leftHandConfidence !== undefined ? { leftHandConfidence } : {}),
      ...(rightHandConfidence !== undefined ? { rightHandConfidence } : {}),
    };
  }

  close(): void {
    this.handLandmarker?.close();
    this.poseLandmarker?.close();
    this.handLandmarker = null;
    this.poseLandmarker = null;
    this.lumaCanvas = null;
    this.lumaCtx = null;
    this.lastTimestampMs = 0;
  }
}
