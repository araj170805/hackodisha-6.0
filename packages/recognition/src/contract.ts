export type QualityHint = 'hands_out_of_frame' | 'too_dark' | 'ok';

export type Decision = 'single' | 'top2' | 'retry';

export interface Candidate {
  sign: string;
  p: number;
}

export type QualityListener = (hint: QualityHint) => void;
export type CandidatesListener = (top3: Candidate[], decision: Decision) => void;

export interface FrameDetectionEvent {
  frame: LandmarkFrame;
  quality: QualityHint;
  segmentationState: SegmentationState;
  leftHandDetected: boolean;
  rightHandDetected: boolean;
  poseDetected: boolean;
  leftHandConfidence?: number;
  rightHandConfidence?: number;
  segmentFrameCount?: number;
  isClassifying?: boolean;
}

export type FrameListener = (event: FrameDetectionEvent) => void;
export type ErrorListener = (error: Error) => void;

export interface Recognizer {
  start(videoElement: HTMLVideoElement): Promise<void>;
  stop(): void;
  onQuality(listener: QualityListener): () => void;
  onCandidates(listener: CandidatesListener): () => void;
  onLivePredictions?(listener: CandidatesListener): () => void;
  onFrame?(listener: FrameListener): () => void;
  onError?(listener: ErrorListener): () => void;
  manualStart(): void;
  manualDone(): void;
}

export type SegmentationState = 'IDLE' | 'SIGNING' | 'COMPLETE';

export interface Point3D {
  x: number;
  y: number;
  z: number;
}

/**
 * Selected upper-body pose landmarks per frame (7 points matching PoseLandmarker indices
 * [0: nose, 11: left_shoulder, 12: right_shoulder, 13: left_elbow, 14: right_elbow,
 *  15: left_wrist, 16: right_wrist]).
 * Missing landmarks must be null or omitted when not detected.
 */
export interface LandmarkFrame {
  tMs: number;
  pose: (Point3D | null)[];
  leftHand: Point3D[] | null;
  rightHand: Point3D[] | null;
  luma?: number;
}

export interface GatingThresholds {
  /** Minimum top-1 probability for an automatic single-candidate decision (default 0.85). */
  singleThreshold: number;
  /** Minimum margin (p1 - p2) required for a single-candidate decision (default 0.20). */
  marginThreshold: number;
  /** Minimum top-1 probability to show top-2 options instead of retry (default 0.60). */
  fallbackThreshold: number;
}

export const DEFAULT_GATING_THRESHOLDS: GatingThresholds = {
  singleThreshold: 0.85,
  marginThreshold: 0.20,
  fallbackThreshold: 0.60,
};

export type SignerSource = 'team imitation' | 'fluent ISL signer' | 'dataset signer';
export type SignerFluency = 'none' | 'learner' | 'fluent';

export interface CaptureTakeMetadata {
  schemaVersion: '1.0.0';
  takeId: string;
  signerId: string;
  signLabel: string;
  dominantHand: 'left' | 'right' | 'ambidextrous';
  lighting: 'bright' | 'normal' | 'low';
  source?: SignerSource;
  fluency?: SignerFluency;
  consentConfirmed: boolean;
  capturedAt: string;
  fpsEstimate: number;
  notes?: string;
}

/**
 * Landmarks-only recording export format for dataset QA & training pipelines.
 * Contains zero video frames, images, or binary media blobs.
 */
export interface CaptureTake {
  metadata: CaptureTakeMetadata;
  poseIndices: readonly number[];
  frames: LandmarkFrame[];
}

export interface CaptureSessionExport {
  schemaVersion: '1.0.0';
  exportedAt: string;
  deviceInfo: {
    userAgent: string;
    platform: string;
  };
  takes: CaptureTake[];
}
