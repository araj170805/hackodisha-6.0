import { act, cleanup, fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import { MemoryRouter, Route, Routes } from "react-router-dom";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import type { Candidate, Decision, FrameDetectionEvent, Point3D } from "@signalcare/recognition";
import { PatientKiosk } from "./PatientKiosk";

const recognition = vi.hoisted(() => ({
  start: vi.fn(),
  stop: vi.fn(),
  onCandidates: vi.fn(),
  onLivePredictions: vi.fn(),
  onFrame: vi.fn(),
  onError: vi.fn(),
  manualStart: vi.fn(),
  manualDone: vi.fn(),
}));

vi.mock("@signalcare/recognition", () => ({
  SignalCareRecognizer: class {
    start = recognition.start;
    stop = recognition.stop;
    onCandidates = recognition.onCandidates;
    onLivePredictions = recognition.onLivePredictions;
    onFrame = recognition.onFrame;
    onError = recognition.onError;
    manualStart = recognition.manualStart;
    manualDone = recognition.manualDone;
    onQuality() {}
  },
}));
vi.mock("../hooks/useConnectivity", () => ({
  useConnectivity: () => ({ online: true, pending: 0, syncError: "" }),
}));
vi.mock("../hooks/useSessionSocket", () => ({
  useSessionSocket: () => ({ status: "offline" }),
}));
vi.mock("../lib/api", () => ({
  api: {
    getSession: async () => ({ id: "test-session" }),
    listSlots: async () => ({ slots: [] }),
    listInstructions: async () => ({ cards: [] }),
  },
}));
vi.mock("../lib/offlineQueue", () => ({ queuedEvents: async () => [] }));

function renderIntake() {
  return render(
    <MemoryRouter initialEntries={["/patient/intake"]}>
      <Routes><Route path="/patient/:step" element={<PatientKiosk />} /></Routes>
    </MemoryRouter>,
  );
}

function startCamera() {
  fireEvent.click(screen.getByRole("button", { name: "Try experimental sign recognition" }));
}

describe("patient sign recognition", () => {
  const stopTrack = vi.fn();
  const stream = { getTracks: () => [{ stop: stopTrack }] } as unknown as MediaStream;
  const getUserMedia = vi.fn();

  beforeEach(() => {
    vi.clearAllMocks();
    sessionStorage.setItem("signalcare.patient-session", "test-session");
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined);
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      clearRect: vi.fn(),
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke: vi.fn(),
      arc: vi.fn(),
      fill: vi.fn(),
      strokeStyle: "",
      fillStyle: "",
      lineWidth: 1,
    } as unknown as CanvasRenderingContext2D);
    recognition.start.mockResolvedValue(undefined);
    getUserMedia.mockResolvedValue(stream);
    vi.stubGlobal("navigator", Object.assign(Object.create(navigator), {
      mediaDevices: { getUserMedia },
    }));
  });

  afterEach(() => {
    cleanup();
    vi.unstubAllGlobals();
    sessionStorage.clear();
  });

  it("starts on the first click, hides reserved classes, and releases the camera", async () => {
    renderIntake();
    expect(getUserMedia).not.toHaveBeenCalled();
    startCamera();
    const stop = await screen.findByRole("button", { name: "Stop camera" });
    const video = document.querySelector("video");
    expect(recognition.start).toHaveBeenCalledWith(video);
    expect(video?.srcObject).toBe(stream);

    const emit = recognition.onCandidates.mock.calls[0]?.[0] as (candidates: Candidate[], decision: Decision) => void;
    act(() => emit([{ sign: "PAIN", p: 0.65 }, { sign: "UNKNOWN", p: 0.30 }], "top2"));
    expect(screen.getByRole("button", { name: /65% model confidence/ })).toBeVisible();
    expect(screen.queryByRole("button", { name: /UNKNOWN/ })).not.toBeInTheDocument();

    fireEvent.click(stop);
    expect(stopTrack).toHaveBeenCalledOnce();
    expect(video?.srcObject).toBeNull();
    startCamera();
    await screen.findByRole("button", { name: "Stop camera" });
    expect(getUserMedia).toHaveBeenCalledTimes(2);
  });

  it("allows another attempt after permission is denied", async () => {
    getUserMedia.mockRejectedValueOnce(new Error("Camera permission denied"));
    renderIntake();
    startCamera();
    expect(await screen.findByText("Camera permission denied")).toBeVisible();
    expect(recognition.start).not.toHaveBeenCalled();
    startCamera();
    await screen.findByRole("button", { name: "Stop camera" });
  });

  it("stops a stream granted after leaving intake", async () => {
    let grant!: (media: MediaStream) => void;
    getUserMedia.mockReturnValueOnce(new Promise<MediaStream>((resolve) => { grant = resolve; }));
    const kiosk = renderIntake();
    startCamera();
    await waitFor(() => expect(getUserMedia).toHaveBeenCalledOnce());
    kiosk.unmount();
    await act(() => grant(stream));
    expect(stopTrack).toHaveBeenCalledOnce();
    expect(recognition.start).not.toHaveBeenCalled();
  });

  it("renders hand/pose landmarks on canvas, updates status, and clears when hands leave", async () => {
    const clearRect = vi.fn();
    const arc = vi.fn();
    const stroke = vi.fn();
    const fill = vi.fn();
    vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
      clearRect,
      beginPath: vi.fn(),
      moveTo: vi.fn(),
      lineTo: vi.fn(),
      stroke,
      arc,
      fill,
      strokeStyle: "",
      fillStyle: "",
      lineWidth: 1,
    } as unknown as CanvasRenderingContext2D);

    renderIntake();
    startCamera();
    await screen.findByRole("button", { name: "Stop camera" });

    const canvas = screen.getByTestId("landmark-canvas");
    expect(canvas).toBeInTheDocument();

    const emitFrame = recognition.onFrame.mock.calls[0]?.[0] as (event: FrameDetectionEvent) => void;
    const hand21: Point3D[] = Array.from({ length: 21 }, (_, i) => ({ x: 0.25 + i * 0.01, y: 0.4 + i * 0.01, z: 0 }));
    const pose7: (Point3D | null)[] = Array.from({ length: 7 }, (_, i) => ({ x: 0.5, y: 0.2 + i * 0.05, z: 0 }));

    act(() => emitFrame({
      frame: { tMs: 100, pose: pose7, leftHand: hand21, rightHand: hand21 },
      quality: "ok",
      segmentationState: "SIGNING",
      leftHandDetected: true,
      rightHandDetected: true,
      poseDetected: true,
      leftHandConfidence: 0.94,
      rightHandConfidence: 0.91,
    }));

    expect(screen.getByText("Movement detected — signing")).toBeVisible();
    expect(screen.getByText("Left hand: 94%")).toBeVisible();
    expect(screen.getByText("Right hand: 91%")).toBeVisible();
    expect(screen.getByText("Pose: Tracked")).toBeVisible();
    // 7 pose + 21 left + 21 right = 49 landmarks (2 arcs each for outline+fill = 98 arc calls)
    expect(arc).toHaveBeenCalledTimes(98);
    expect(stroke).toHaveBeenCalledTimes(6);

    // Hands leave the frame -> canvas cleared and no hand dots drawn
    clearRect.mockClear();
    arc.mockClear();
    act(() => emitFrame({
      frame: { tMs: 133, pose: [null, null, null, null, null, null, null], leftHand: null, rightHand: null },
      quality: "hands_out_of_frame",
      segmentationState: "IDLE",
      leftHandDetected: false,
      rightHandDetected: false,
      poseDetected: false,
    }));

    expect(clearRect).toHaveBeenCalled();
    expect(arc).not.toHaveBeenCalled();
    expect(screen.getByText("Left hand: Not in view")).toBeVisible();
    expect(screen.getByText("Right hand: Not in view")).toBeVisible();
  });

  it("handles unavailable camera, camera in use, and unsupported browser gracefully", async () => {
    getUserMedia.mockRejectedValueOnce(Object.assign(new Error("Requested device not found"), { name: "NotFoundError" }));
    renderIntake();
    startCamera();
    expect(await screen.findByText(/No camera was found on this device/)).toBeVisible();

    getUserMedia.mockRejectedValueOnce(Object.assign(new Error("Could not start video source"), { name: "NotReadableError" }));
    startCamera();
    expect(await screen.findByText(/Camera is already in use by another app or tab/)).toBeVisible();

    vi.stubGlobal("navigator", Object.assign(Object.create(navigator), { mediaDevices: undefined }));
    startCamera();
    expect(await screen.findByText(/Camera access is not supported in this browser/)).toBeVisible();
  });

  it("keeps result message intact across IDLE frames and surfaces low-confidence ONNX readouts safely", async () => {
    getUserMedia.mockResolvedValue(stream);
    recognition.start.mockResolvedValue(undefined);

    renderIntake();
    startCamera();
    await waitFor(() => expect(recognition.start).toHaveBeenCalledOnce());

    const emitCandidates = recognition.onCandidates.mock.calls[0]?.[0] as (candidates: Candidate[], decision: Decision) => void;
    const emitFrame = recognition.onFrame.mock.calls[0]?.[0] as (event: FrameDetectionEvent) => void;

    act(() => emitCandidates([{ sign: "CHEST", p: 0.72 }, { sign: "PAIN", p: 0.19 }], "top2"));
    expect(screen.getAllByText("Suggestion — please review")).toHaveLength(2);
    expect(screen.getByRole("button", { name: /72% model confidence/ })).toBeVisible();

    // Subsequent IDLE frames with jittering hand confidence must not overwrite result banner.
    act(() =>
      emitFrame({
        frame: { tMs: 120, pose: [{ x: 0.5, y: 0.3, z: 0 }], leftHand: [{ x: 0.4, y: 0.5, z: 0 }], rightHand: null },
        quality: "ok",
        segmentationState: "IDLE",
        leftHandDetected: true,
        rightHandDetected: false,
        poseDetected: true,
        leftHandConfidence: 0.95,
        segmentFrameCount: 0,
        isClassifying: false,
      }),
    );
    expect(screen.getAllByText("Suggestion — please review")).toHaveLength(2);
    expect(screen.queryByText("Hand detected — ready for sign")).not.toBeInTheDocument();

    // Low-confidence retry must display non-clickable model predictions while keeping UNKNOWN/NO-SIGN off suggestion buttons.
    act(() =>
      emitCandidates(
        [{ sign: "NO-SIGN", p: 0.44 }, { sign: "CHEST", p: 0.25 }, { sign: "UNKNOWN", p: 0.14 }],
        "retry",
      ),
    );
    expect(screen.getByText("Sign analyzed — low confidence")).toBeVisible();
    expect(screen.getByText("44%")).toBeVisible();
    expect(screen.getByText("25%")).toBeVisible();
    expect(screen.getByText("14%")).toBeVisible();
    const lowConfRegion = screen.getByRole("region", { name: "Captured sign low confidence predictions" });
    expect(within(lowConfRegion).queryByRole("button")).not.toBeInTheDocument();
    expect(screen.queryByRole("button", { name: /UNKNOWN|NO-SIGN/i })).not.toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: /Try again/ }));
    expect(screen.queryByText("Sign analyzed — low confidence")).not.toBeInTheDocument();
  });

  it("supports manualStart and manualDone capture buttons with live segment frame count", async () => {
    getUserMedia.mockResolvedValue(stream);
    recognition.start.mockResolvedValue(undefined);

    renderIntake();
    startCamera();
    await waitFor(() => expect(recognition.start).toHaveBeenCalledOnce());

    const emitFrame = recognition.onFrame.mock.calls[0]?.[0] as (event: FrameDetectionEvent) => void;
    fireEvent.click(screen.getByRole("button", { name: "Start sign capture (manual)" }));
    expect(recognition.manualStart).toHaveBeenCalledOnce();

    act(() =>
      emitFrame({
        frame: { tMs: 150, pose: [{ x: 0.5, y: 0.3, z: 0 }], leftHand: [{ x: 0.4, y: 0.5, z: 0 }], rightHand: null },
        quality: "ok",
        segmentationState: "SIGNING",
        leftHandDetected: true,
        rightHandDetected: false,
        poseDetected: true,
        leftHandConfidence: 0.96,
        segmentFrameCount: 12,
        isClassifying: false,
      }),
    );
    expect(screen.getByText("Capturing sign: 12 frames")).toBeVisible();

    fireEvent.click(screen.getByRole("button", { name: "Analyze captured sign now" }));
    expect(recognition.manualDone).toHaveBeenCalledOnce();
    expect(screen.getByText("Analyzing captured sign...")).toBeVisible();
  });

  it("displays real-time Top-3 live predictions and low-confidence gate while signing", async () => {
    getUserMedia.mockResolvedValue(stream);
    recognition.start.mockResolvedValue(undefined);

    renderIntake();
    startCamera();
    await waitFor(() => expect(recognition.start).toHaveBeenCalledOnce());

    expect(screen.getByText("1. Waiting for data... (0.0%)")).toBeVisible();
    const emitLive = recognition.onLivePredictions.mock.calls[0]?.[0] as (
      candidates: Candidate[],
      decision: Decision,
    ) => void;

    act(() =>
      emitLive(
        [
          { sign: "PAIN", p: 0.425 },
          { sign: "CHEST", p: 0.21 },
          { sign: "NO-SIGN", p: 0.12 },
        ],
        "retry",
      ),
    );
    expect(screen.getByText("1. Pain (PAIN) (42.5%)")).toBeVisible();
    expect(screen.getByText("2. Chest pain (CHEST) (21.0%)")).toBeVisible();
    expect(screen.getByText("3. Rest (NO-SIGN) (12.0%)")).toBeVisible();
    expect(screen.getByText("Low Confidence: Please Retry")).toBeVisible();

    act(() =>
      emitLive(
        [
          { sign: "FEVER", p: 0.891 },
          { sign: "HEAD", p: 0.045 },
          { sign: "PAIN", p: 0.02 },
        ],
        "single",
      ),
    );
    expect(screen.getByText("1. Fever (FEVER) (89.1%)")).toBeVisible();
    expect(screen.queryByText("Low Confidence: Please Retry")).not.toBeVisible();
  });
});
