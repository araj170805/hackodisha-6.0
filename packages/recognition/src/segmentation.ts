import type { LandmarkFrame, SegmentationState } from './contract.js';
import { normalizeFrame } from './features.js';
import { NUM_TOTAL_LANDMARKS } from './vocab.js';

export interface SegmentationConfig {
  /** Normalized per-frame hand/wrist motion energy above which signing starts. */
  startMotionThreshold: number;
  /** Normalized per-frame hand/wrist motion energy below which signing is considered still. */
  stopMotionThreshold: number;
  /** Consecutive active frames required to enter SIGNING from IDLE. */
  minActiveFrames: number;
  /** Consecutive still/missing-hand frames required to complete a sign. */
  endHoldFrames: number;
  /** Minimum frames in buffer before a completed segment is emitted for classification. */
  minSignFrames: number;
  /** Maximum buffered frames per sign segment before auto-completing. */
  maxSignFrames: number;
  /** Pre-roll frames kept in IDLE so sign onset is not clipped. */
  preRollFrames: number;
}

export const DEFAULT_SEGMENTATION_CONFIG: SegmentationConfig = {
  startMotionThreshold: 0.018,
  stopMotionThreshold: 0.012,
  minActiveFrames: 2,
  endHoldFrames: 5,
  minSignFrames: 5,
  maxSignFrames: 36,
  preRollFrames: 4,
};

function computeHandEnergy(prevNorm: Float32Array | null, currNorm: Float32Array): number {
  if (!prevNorm) return 0;
  let sumSq = 0;
  let count = 0;

  // Compare 2D (x, y) motion of pose wrists (5, 6) and hands (7..48) present in both frames
  // so noisy monocular z-depth jitter or single-frame hand dropouts do not stall completion.
  for (let lm = 5; lm < NUM_TOTAL_LANDMARKS; lm++) {
    const base = lm * 3;
    const cx = currNorm[base]!;
    const cy = currNorm[base + 1]!;
    const px = prevNorm[base]!;
    const py = prevNorm[base + 1]!;
    if ((cx !== 0 || cy !== 0) && (px !== 0 || py !== 0)) {
      const dx = cx - px;
      const dy = cy - py;
      sumSq += dx * dx + dy * dy;
      count += 2;
    }
  }
  return count > 0 ? Math.sqrt(sumSq / count) : 0;
}

function hasAnyHand(frame: LandmarkFrame): boolean {
  return (
    (frame.leftHand !== null && frame.leftHand.length > 0) ||
    (frame.rightHand !== null && frame.rightHand.length > 0)
  );
}

/**
 * Deterministic sign segmentation state machine: IDLE -> SIGNING -> COMPLETE.
 * Supports both automatic motion-based boundaries and explicit manualStart()/manualDone() overrides.
 */
export class SegmentationStateMachine {
  private state: SegmentationState = 'IDLE';
  private readonly cfg: SegmentationConfig;
  private prevNorm: Float32Array | null = null;
  private preRoll: LandmarkFrame[] = [];
  private segmentBuffer: LandmarkFrame[] = [];
  private recentHandFrames: LandmarkFrame[] = [];
  private activeStreak = 0;
  private idleStreak = 0;
  private stillInIdle = 0;
  private manualMode = false;

  constructor(config: Partial<SegmentationConfig> = {}) {
    this.cfg = { ...DEFAULT_SEGMENTATION_CONFIG, ...config };
  }

  getState(): SegmentationState {
    return this.state;
  }

  isManualMode(): boolean {
    return this.manualMode;
  }

  getSegmentFrameCount(): number {
    return this.state === 'SIGNING' ? this.segmentBuffer.length : 0;
  }

  reset(): void {
    this.state = 'IDLE';
    this.prevNorm = null;
    this.preRoll = [];
    this.segmentBuffer = [];
    this.recentHandFrames = [];
    this.activeStreak = 0;
    this.idleStreak = 0;
    this.stillInIdle = 0;
    this.manualMode = false;
  }

  manualStart(): void {
    this.manualMode = true;
    this.state = 'SIGNING';
    this.segmentBuffer = [...this.preRoll];
    this.preRoll = [];
    this.activeStreak = 0;
    this.idleStreak = 0;
  }

  /**
   * Ends manual recording and returns the captured frames if non-empty, transitioning through COMPLETE -> IDLE.
   */
  manualDone(): LandmarkFrame[] | null {
    if (this.state !== 'SIGNING') {
      this.manualMode = false;
      this.state = 'IDLE';
      this.segmentBuffer = [];
      if (this.recentHandFrames.length >= this.cfg.minSignFrames) {
        const capturedRecent = [...this.recentHandFrames];
        this.recentHandFrames = [];
        return capturedRecent;
      }
      return null;
    }
    this.state = 'COMPLETE';
    const captured = this.segmentBuffer.length > 0 ? [...this.segmentBuffer] : null;
    this.manualMode = false;
    this.segmentBuffer = [];
    this.recentHandFrames = [];
    this.idleStreak = 0;
    this.activeStreak = 0;
    this.state = 'IDLE';
    return captured;
  }

  /**
   * Feeds one LandmarkFrame. Returns a completed segment when transitioning through COMPLETE, or null otherwise.
   */
  push(frame: LandmarkFrame): LandmarkFrame[] | null {
    const currNorm = normalizeFrame(frame);
    const energy = computeHandEnergy(this.prevNorm, currNorm);
    this.prevNorm = currNorm;
    const handsPresent = hasAnyHand(frame);

    if (handsPresent) {
      this.recentHandFrames.push(frame);
      if (this.recentHandFrames.length > this.cfg.maxSignFrames) {
        this.recentHandFrames.shift();
      }
    }

    if (this.manualMode && this.state === 'SIGNING') {
      this.segmentBuffer.push(frame);
      if (this.segmentBuffer.length >= this.cfg.maxSignFrames) {
        return this.manualDone();
      }
      return null;
    }

    if (this.state === 'IDLE') {
      this.preRoll.push(frame);
      if (this.preRoll.length > this.cfg.preRollFrames) {
        this.preRoll.shift();
      }

      if (handsPresent && energy >= this.cfg.startMotionThreshold) {
        this.stillInIdle = 0;
        this.activeStreak += 1;
        if (this.activeStreak >= this.cfg.minActiveFrames) {
          this.state = 'SIGNING';
          this.segmentBuffer = [...this.preRoll];
          this.preRoll = [];
          this.activeStreak = 0;
          this.idleStreak = 0;
        }
      } else if (handsPresent) {
        // Tolerate a single duplicate/low-delta frame (e.g. 60Hz loop over 30fps webcam) before resetting active motion streak.
        this.stillInIdle += 1;
        if (this.stillInIdle >= 2) {
          this.activeStreak = 0;
        }
      } else {
        this.stillInIdle = 0;
        this.activeStreak = 0;
      }
      return null;
    }

    if (this.state === 'SIGNING') {
      this.segmentBuffer.push(frame);

      if (!handsPresent || energy <= this.cfg.stopMotionThreshold) {
        this.idleStreak += 1;
      } else {
        this.idleStreak = 0;
      }

      const reachedEnd =
        this.idleStreak >= this.cfg.endHoldFrames ||
        this.segmentBuffer.length >= this.cfg.maxSignFrames;

      if (reachedEnd) {
        this.state = 'COMPLETE';
        const trimEnd = Math.max(
          this.cfg.minSignFrames,
          this.segmentBuffer.length - Math.floor(this.idleStreak / 2)
        );
        const valid = this.segmentBuffer.length >= this.cfg.minSignFrames;
        const completed = valid ? this.segmentBuffer.slice(0, trimEnd) : null;

        this.segmentBuffer = [];
        this.recentHandFrames = [];
        this.idleStreak = 0;
        this.activeStreak = 0;
        this.state = 'IDLE';
        return completed;
      }
    }

    return null;
  }
}
