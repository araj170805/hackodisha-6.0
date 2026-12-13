import {
  ArrowLeft,
  ArrowRight,
  Camera,
  Check,
  CheckCircle2,
  CircleHelp,
  Hand,
  Heart,
  LoaderCircle,
  LockKeyhole,
  MessageCircle,
  RotateCcw,
  ShieldCheck,
  Trash2,
  Volume2,
} from "lucide-react";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { Link, Navigate, useLocation, useNavigate, useParams } from "react-router-dom";
import type {
  Candidate,
  Decision,
  FrameDetectionEvent,
  Point3D,
  QualityHint,
  SegmentationState,
  SignalCareRecognizer,
} from "@signalcare/recognition";
import { AuthForm } from "../components/AuthForm";
import { Brand, ConnectionStatus, DemoNotice, EmptyState, NetworkStatus, Notice, StatusTag } from "../components/ui";
import { useConnectivity } from "../hooks/useConnectivity";
import { useSessionSocket } from "../hooks/useSessionSocket";
import { api, ApiError, getAuthToken } from "../lib/api";
import { enqueueEvent, queuedEvents } from "../lib/offlineQueue";
import type { CareEvent, CareSession, ClinicalSlot, InstructionCard } from "../types";

const SESSION_KEY = "signalcare.patient-session";
const isDemoMode = import.meta.env.DEV && import.meta.env.VITE_DEMO_MODE !== "false";
const LABELS: Record<string, { en: string; hi: string }> = {
  PAIN: { en: "Pain", hi: "दर्द" },
  HELP: { en: "I need help", hi: "मुझे मदद चाहिए" },
  CHEST: { en: "Chest pain", hi: "सीने में दर्द" },
  STOMACH: { en: "Stomach pain", hi: "पेट दर्द" },
  HEAD: { en: "Headache", hi: "सिरदर्द" },
  BREATHLESS: { en: "Breathing difficulty", hi: "साँस लेने में कठिनाई" },
  FEVER: { en: "Fever", hi: "बुखार" },
  VOMIT: { en: "Nausea or vomiting", hi: "उल्टी या मतली" },
  YES: { en: "Yes", hi: "हाँ" },
  NO: { en: "No", hi: "नहीं" },
  BLEEDING: { en: "Bleeding", hi: "खून बहना" },
  DIZZY: { en: "Dizziness", hi: "चक्कर" },
  BACK: { en: "Back pain", hi: "पीठ दर्द" },
  COUGH: { en: "Cough", hi: "खाँसी" },
  WEAKNESS: { en: "Weakness", hi: "कमज़ोरी" },
  DOCTOR: { en: "Need a doctor", hi: "डॉक्टर चाहिए" },
  WATER: { en: "Water", hi: "पानी" },
  MEDICINE: { en: "Medicine", hi: "दवाई" },
  ALLERGY: { en: "Allergy", hi: "एलर्जी" },
  DIABETES: { en: "Diabetes", hi: "मधुमेह" },
  "BLOOD-PRESSURE": { en: "Blood pressure", hi: "रक्तचाप" },
  PREGNANT: { en: "Pregnant", hi: "गर्भवती" },
  TODAY: { en: "Today", hi: "आज" },
  YESTERDAY: { en: "Yesterday", hi: "कल" },
  OTHER: { en: "Something else", hi: "कुछ और" },
};

const COPY = {
  en: {
    welcome: "Welcome to SIGNAL CARE",
    welcomeText: "Let’s make it easier to share what you want your doctor to know.",
    start: "Start",
    privacy: "Your choices matter",
    consentTitle: "Before we begin",
    consentText: "This prototype can collect symptom details you choose to share. Camera use is optional and starts only if you ask for it. Camera video stays on this device and is never uploaded or saved.",
    consentCheck: "I understand and choose to continue with this prototype.",
    decline: "I do not want to continue",
    consentStart: "Continue with manual input",
    intakeTitle: "Tell your doctor",
    intakeText: "Choose a symptom or answer a simple question. Every item starts unconfirmed.",
    chooseSymptom: "What would you like to share?",
    symptomHelp: "Choose a visual option. You can correct or remove it before sharing.",
    details: "Add a detail (optional)",
    savedDetails: "Your suggestions",
    confirm: "Confirm",
    correct: "Correct",
    remove: "Remove",
    review: "Review information",
    reviewTitle: "Check your information",
    confirmed: "Confirmed by you",
    unconfirmed: "Not confirmed",
    unanswered: "Unanswered",
    finalConfirm: "I have reviewed this information",
    submit: "Share with my doctor",
    waiting: "Your information",
    sentTitle: "Your update is ready",
    sentText: "The doctor can review the confirmed details when they are synchronized. No diagnosis has been made.",
    instructions: "Instructions from your care team",
    understood: "Understood",
    repeat: "Please repeat",
    camera: "Try experimental sign recognition",
    cameraLocal: "Experimental prototype · processed in this browser only · manual input always works",
    retry: "Try again",
    addManual: "Add this as an unconfirmed suggestion",
    noSuggestions: "No items yet",
    noSuggestionsText: "Choose a symptom or add a detail above. You can also leave every question unanswered.",
    back: "Back",
    disconnect: "Camera could not start",
    processing: "Recognition is loading",
    candidate: "Suggestion — please review",
    disconnected: "Offline. Your confirmed structured updates are saved on this device and will sync when reconnected.",
    modelCaution: "The recognition model uses synthetic training data and is not ISL-expert or clinically validated.",
  },
  hi: {
    welcome: "SIGNAL CARE में आपका स्वागत है",
    welcomeText: "डॉक्टर को अपनी बात बताना अब आसान बनाएं।",
    start: "शुरू करें",
    privacy: "आपकी पसंद महत्वपूर्ण है",
    consentTitle: "शुरू करने से पहले",
    consentText: "यह प्रोटोटाइप आपके चुने हुए लक्षणों की जानकारी ले सकता है। कैमरा वैकल्पिक है और केवल आपके कहने पर शुरू होगा। वीडियो इसी डिवाइस पर रहता है; इसे अपलोड या सेव नहीं किया जाता।",
    consentCheck: "मैं समझता/समझती हूँ और इस प्रोटोटाइप को जारी रखना चाहता/चाहती हूँ।",
    decline: "मैं जारी नहीं रखना चाहता/चाहती",
    consentStart: "मैनुअल जानकारी जारी रखें",
    intakeTitle: "डॉक्टर को बताएं",
    intakeText: "लक्षण चुनें या एक आसान सवाल का जवाब दें। हर जानकारी पहले अपुष्ट रहती है।",
    chooseSymptom: "आप क्या साझा करना चाहेंगे?",
    symptomHelp: "एक विकल्प चुनें। साझा करने से पहले आप उसे सुधार या हटा सकते हैं।",
    details: "विवरण जोड़ें (वैकल्पिक)",
    savedDetails: "आपके सुझाव",
    confirm: "पुष्टि करें",
    correct: "सुधारें",
    remove: "हटाएं",
    review: "जानकारी देखें",
    reviewTitle: "अपनी जानकारी जांचें",
    confirmed: "आपने पुष्टि की",
    unconfirmed: "पुष्टि नहीं की",
    unanswered: "अनुत्तरित",
    finalConfirm: "मैंने यह जानकारी देख ली है",
    submit: "डॉक्टर के साथ साझा करें",
    waiting: "आपकी जानकारी",
    sentTitle: "आपकी जानकारी तैयार है",
    sentText: "सिंक होने पर डॉक्टर आपकी पुष्टि की गई जानकारी देख सकते हैं। कोई निदान नहीं किया गया है।",
    instructions: "आपकी देखभाल टीम के निर्देश",
    understood: "समझ गया/गई",
    repeat: "कृपया दोहराएं",
    camera: "प्रायोगिक संकेत पहचान आज़माएं",
    cameraLocal: "प्रोटोटाइप · केवल इसी ब्राउज़र में प्रोसेस होता है · मैनुअल विकल्प हमेशा उपलब्ध",
    retry: "फिर प्रयास करें",
    addManual: "इसे अपुष्ट सुझाव के रूप में जोड़ें",
    noSuggestions: "अभी कोई जानकारी नहीं",
    noSuggestionsText: "ऊपर लक्षण चुनें या विवरण जोड़ें। सभी सवाल छोड़ना भी ठीक है।",
    back: "वापस",
    disconnect: "कैमरा शुरू नहीं हो सका",
    processing: "पहचान लोड हो रही है",
    candidate: "सुझाव — कृपया जांचें",
    disconnected: "ऑफ़लाइन। आपकी संरचित जानकारी इस डिवाइस पर सेव है और कनेक्शन लौटने पर सिंक होगी।",
    modelCaution: "पहचान मॉडल सिंथेटिक डेटा से प्रशिक्षित है; ISL विशेषज्ञ या चिकित्सकीय सत्यापन नहीं हुआ है।",
  },
} as const;

const HAND_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [0, 1], [1, 2], [2, 3], [3, 4],
  [0, 5], [5, 6], [6, 7], [7, 8],
  [5, 9], [9, 10], [10, 11], [11, 12],
  [9, 13], [13, 14], [14, 15], [15, 16],
  [13, 17], [0, 17], [17, 18], [18, 19], [19, 20],
];

// Pose indices correspond to shared/vocabulary.json: [0:nose, 1:L_shoulder, 2:R_shoulder, 3:L_elbow, 4:R_elbow, 5:L_wrist, 6:R_wrist]
const POSE_CONNECTIONS: ReadonlyArray<readonly [number, number]> = [
  [1, 2], [1, 3], [3, 5], [2, 4], [4, 6],
];

interface DetectionStatus {
  leftHand: boolean;
  rightHand: boolean;
  pose: boolean;
  segmentationState: SegmentationState;
  leftConfidence?: number;
  rightConfidence?: number;
  segmentFrameCount: number;
  isClassifying: boolean;
}

const EMPTY_DETECTION_STATUS: DetectionStatus = {
  leftHand: false,
  rightHand: false,
  pose: false,
  segmentationState: "IDLE",
  segmentFrameCount: 0,
  isClassifying: false,
};

function formatCameraError(err: unknown, fallback: string): string {
  if (!(err instanceof Error)) return fallback;
  if (err.name === "NotAllowedError" || err.name === "PermissionDeniedError") {
    return err.message.toLowerCase().includes("denied")
      ? err.message
      : "Camera permission was denied. Allow camera access in browser settings or use tap input.";
  }
  if (err.name === "NotFoundError" || err.name === "DevicesNotFoundError") {
    return "No camera was found on this device. Connect a camera or use manual tap input.";
  }
  if (err.name === "NotReadableError" || err.name === "TrackStartError") {
    return "Camera is already in use by another app or tab. Close it and try again.";
  }
  if (err.name === "OverconstrainedError") {
    return "Camera does not support the requested resolution. Try another camera or use tap input.";
  }
  return err.message || fallback;
}

function drawLandmarksOverlay(
  canvas: HTMLCanvasElement,
  video: HTMLVideoElement,
  event: FrameDetectionEvent,
): void {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  const width = canvas.clientWidth || video.clientWidth || 640;
  const height = canvas.clientHeight || video.clientHeight || 480;
  if (canvas.width !== width) canvas.width = width;
  if (canvas.height !== height) canvas.height = height;

  ctx.clearRect(0, 0, width, height);

  const vw = video.videoWidth || width;
  const vh = video.videoHeight || height;
  const scale = Math.max(width / vw, height / vh);
  const drawW = vw * scale;
  const drawH = vh * scale;
  const offsetX = (width - drawW) / 2;
  const offsetY = (height - drawH) / 2;

  const project = (pt: Point3D) => ({
    // Mirror horizontally to match `.camera-video { transform: scaleX(-1); }` and `object-fit: cover`.
    x: offsetX + (1 - pt.x) * drawW,
    y: offsetY + pt.y * drawH,
  });

  const drawSkeleton = (
    points: (Point3D | null)[] | null,
    connections: ReadonlyArray<readonly [number, number]>,
    color: string,
    radius: number,
  ) => {
    if (!points || points.length === 0) return;
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(15, 23, 42, 0.7)";
    ctx.lineWidth = 4.5;
    ctx.beginPath();
    for (const [a, b] of connections) {
      const pa = points[a];
      const pb = points[b];
      if (!pa || !pb) continue;
      const p1 = project(pa);
      const p2 = project(pb);
      ctx.moveTo(p1.x, p1.y);
      ctx.lineTo(p2.x, p2.y);
    }
    ctx.stroke();

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.5;
    ctx.stroke();

    for (const pt of points) {
      if (!pt) continue;
      const p = project(pt);
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius + 1.5, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
      ctx.fill();
      ctx.beginPath();
      ctx.arc(p.x, p.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = color;
      ctx.fill();
    }
  };

  drawSkeleton(event.frame.pose, POSE_CONNECTIONS, "#38bdf8", 4.5);
  drawSkeleton(event.frame.leftHand, HAND_CONNECTIONS, "#22c55e", 4);
  drawSkeleton(event.frame.rightHand, HAND_CONNECTIONS, "#f59e0b", 4);
}

function makeId(): string {
  return crypto.randomUUID();
}

function materializeSlotMap(
  existing: ClinicalSlot[],
  events: CareEvent[],
  sessionId: string,
): ClinicalSlot[] {
  const slots = new Map(existing.map((slot) => [slot.id, slot]));
  for (const event of events) {
    const payload = event.payload;
    if (event.type === "slot.removed" && typeof payload.slotId === "string") {
      slots.delete(payload.slotId);
      continue;
    }
    if (["slot.proposed", "slot.confirmed", "slot.corrected"].includes(event.type)) {
      const slot = payload.slot as ClinicalSlot | undefined;
      if (slot?.id) slots.set(slot.id, { ...slot, sessionId });
    }
  }
  return Array.from(slots.values()).sort((a, b) => a.ts.localeCompare(b.ts));
}

export function PatientKiosk() {
  const { step = "welcome" } = useParams();
  const navigate = useNavigate();
  const location = useLocation();
  const [language, setLanguage] = useState<"en" | "hi">(
    sessionStorage.getItem("signalcare.language") === "hi" ? "hi" : "en",
  );
  const text = COPY[language];
  const [sessionId, setSessionId] = useState<string | null>(() => sessionStorage.getItem(SESSION_KEY));
  const [session, setSession] = useState<CareSession | null>(null);
  const [slots, setSlots] = useState<ClinicalSlot[]>([]);
  const [cards, setCards] = useState<InstructionCard[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [consent, setConsent] = useState(false);
  const [symptomChoice, setSymptomChoice] = useState("");
  const [detailName, setDetailName] = useState("location");
  const [detailValue, setDetailValue] = useState("");
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editingValue, setEditingValue] = useState("");
  const [finalReviewConfirmed, setFinalReviewConfirmed] = useState(false);
  const [cameraError, setCameraError] = useState("");
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [recognitionState, setRecognitionState] = useState("idle");
  const [quality, setQuality] = useState<QualityHint>("hands_out_of_frame");
  const [detectionStatus, setDetectionStatus] = useState<DetectionStatus>(EMPTY_DETECTION_STATUS);
  const [candidates, setCandidates] = useState<Candidate[]>([]);
  const [decision, setDecision] = useState<Decision>("retry");
  const [hasSignResult, setHasSignResult] = useState(false);
  const [rawTopPredictions, setRawTopPredictions] = useState<Candidate[]>([]);
  const [livePredictions, setLivePredictions] = useState<Candidate[]>([]);
  const [liveDecision, setLiveDecision] = useState<Decision>("retry");
  const [manualCaptureActive, setManualCaptureActive] = useState(false);
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const streamRef = useRef<MediaStream | null>(null);
  const recognizerRef = useRef<SignalCareRecognizer | null>(null);
  const cameraAttempt = useRef<symbol | null>(null);
  const lastTelemetryRef = useRef<string>("");
  const resultLockUntilRef = useRef<number>(0);
  const { online, pending, syncError } = useConnectivity("patient");
  const connectSocket = ["intake", "review", "waiting", "instructions"].includes(step);

  const reloadData = useCallback(async () => {
    if (!sessionId) return;
    try {
      const [sessionResponse, slotResponse, localEvents] = await Promise.all([
        api.getSession(sessionId, "patient"),
        api.listSlots(sessionId, "patient"),
        queuedEvents(sessionId),
      ]);
      setSession(sessionResponse);
      setSlots(materializeSlotMap(slotResponse.slots, localEvents, sessionId));
      setError("");
    } catch (loadError) {
      if (loadError instanceof ApiError && loadError.status === 0) {
        try {
          setSlots(materializeSlotMap([], await queuedEvents(sessionId), sessionId));
        } catch (queueError) {
          setError(queueError instanceof Error ? queueError.message : "Could not load saved details.");
        }
      } else {
        setError(loadError instanceof Error ? loadError.message : "Could not load this session.");
      }
    }
  }, [sessionId]);

  const reloadCards = useCallback(async () => {
    if (!sessionId) return;
    try {
      const result = await api.listInstructions(sessionId, "patient");
      setCards(result.cards.filter((card) => card.doctorApproved));
    } catch (loadError) {
      if (!(loadError instanceof ApiError && loadError.status === 0)) {
        setError(loadError instanceof Error ? loadError.message : "Could not load instructions.");
      }
    }
  }, [sessionId]);

  const onSessionEvent = useCallback((event: CareEvent) => {
    if (event.type.startsWith("slot.")) void reloadData();
    if (event.type === "instruction.delivered") void reloadCards();
  }, [reloadCards, reloadData]);
  const { status: socketStatus } = useSessionSocket(connectSocket ? sessionId : null, onSessionEvent);

  useEffect(() => {
    sessionStorage.setItem("signalcare.language", language);
  }, [language]);

  useEffect(() => {
    if (sessionId && connectSocket) {
      void reloadData();
      void reloadCards();
    }
  }, [connectSocket, reloadCards, reloadData, sessionId]);

  const clearOverlayCanvas = useCallback(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    ctx?.clearRect(0, 0, canvas.width, canvas.height);
  }, []);

  const releaseCamera = useCallback(() => {
    cameraAttempt.current = null;
    lastTelemetryRef.current = "";
    recognizerRef.current?.stop();
    recognizerRef.current = null;
    streamRef.current?.getTracks().forEach((track) => track.stop());
    streamRef.current = null;
    if (videoRef.current) videoRef.current.srcObject = null;
    clearOverlayCanvas();
  }, [clearOverlayCanvas]);

  useEffect(() => {
    if (step !== "intake") {
      setCameraActive(false);
      setCameraBusy(false);
      setDetectionStatus(EMPTY_DETECTION_STATUS);
      setCandidates([]);
      setDecision("retry");
      setHasSignResult(false);
      setRawTopPredictions([]);
      setLivePredictions([]);
      setLiveDecision("retry");
      setManualCaptureActive(false);
      resultLockUntilRef.current = 0;
    }
    return releaseCamera;
  }, [releaseCamera, step]);

  async function beginSession() {
    if (!consent) return;
    setLoading(true);
    setError("");
    try {
      const created = await api.createSession("patient", false);
      await api.setConsent(created.id, true);
      sessionStorage.setItem(SESSION_KEY, created.id);
      setSessionId(created.id);
      setSession(created);
      setSlots([]);
      navigate("/patient/intake");
    } catch (startError) {
      setError(startError instanceof Error ? startError.message : "Could not start a session. Please try again.");
    } finally {
      setLoading(false);
    }
  }

  async function beginPatientAccess() {
    if (isDemoMode) {
      navigate("/patient/consent");
      return;
    }
    if (!getAuthToken()) {
      navigate("/patient/login");
      return;
    }
    setLoading(true);
    setError("");
    try {
      const currentUser = await api.currentUser();
      if (currentUser.role !== "patient") {
        setError("This account cannot access the patient kiosk. Sign in with a patient account.");
        return;
      }
      navigate("/patient/consent");
    } catch (accessError) {
      setError(accessError instanceof Error ? accessError.message : "Could not verify your account.");
    } finally {
      setLoading(false);
    }
  }

  async function saveEvent(type: string, payload: Record<string, unknown>) {
    if (!sessionId) {
      setError("Start a session before adding information.");
      return false;
    }
    setError("");
    try {
      const result = await enqueueEvent(sessionId, type, payload, "patient");
      if (type === "slot.removed" && typeof payload.slotId === "string") {
        setSlots((current) => current.filter((slot) => slot.id !== payload.slotId));
      } else {
        const slot = payload.slot as ClinicalSlot | undefined;
        if (slot) {
          setSlots((current) => materializeSlotMap(current, [{
            sessionId,
            seq: result.event.seq,
            ts: result.event.ts,
            type,
            payload: result.event.payload,
          }], sessionId));
        }
      }
      if (result.syncError) setError(result.syncError);
      else if (result.pending > 0) setError(text.disconnected);
      return true;
    } catch (saveError) {
      setError(saveError instanceof Error ? saveError.message : "Could not save this update.");
      return false;
    }
  }

  async function createSuggestion(name: string, value: string, source: "sign" | "tap", confidence: number) {
    const slot: ClinicalSlot = {
      id: makeId(),
      sessionId: sessionId ?? "",
      name,
      value,
      source,
      confidence,
      confirmed: false,
      ts: new Date().toISOString(),
    };
    if (await saveEvent("slot.proposed", { slot })) {
      setSymptomChoice("");
      setDetailValue("");
    }
  }

  async function confirmSlot(slot: ClinicalSlot) {
    await saveEvent("slot.confirmed", { slot: { ...slot, confirmed: true } });
  }

  async function correctSlot(slot: ClinicalSlot) {
    if (!editingValue.trim()) return;
    const corrected: ClinicalSlot = {
      ...slot,
      value: editingValue.trim(),
      source: "tap",
      confidence: 1,
      confirmed: true,
      ts: new Date().toISOString(),
    };
    if (await saveEvent("slot.corrected", { slot: corrected })) {
      setEditingId(null);
      setEditingValue("");
    }
  }

  async function removeSlot(slotId: string) {
    await saveEvent("slot.removed", { slotId });
  }

  async function finalizeIntake() {
    const result = await saveEvent("intake.finalized", {
      confirmedSlotIds: slots.filter((slot) => slot.confirmed).map((slot) => slot.id),
      unconfirmedSlotIds: slots.filter((slot) => !slot.confirmed).map((slot) => slot.id),
    });
    if (result) {
      if (online) {
        try {
          await api.evaluateRules(sessionId!, "patient");
        } catch (evaluateError) {
          if (!(evaluateError instanceof ApiError && evaluateError.status === 0)) {
            setError(evaluateError instanceof Error ? evaluateError.message : "Could not evaluate draft rules.");
            return;
          }
        }
      }
      navigate("/patient/waiting");
    }
  }

  async function startRecognition() {
    const video = videoRef.current;
    if (!video || cameraAttempt.current) return;
    if (!navigator.mediaDevices?.getUserMedia) {
      setCameraError("Camera access is not supported in this browser or non-HTTPS context. Continue with manual tap input.");
      return;
    }
    const attempt = Symbol();
    cameraAttempt.current = attempt;
    setCameraBusy(true);
    setCameraError("");
    setDetectionStatus(EMPTY_DETECTION_STATUS);
    setRecognitionState(text.processing);
    try {
      const { SignalCareRecognizer } = await import("@signalcare/recognition");
      if (cameraAttempt.current !== attempt) return;
      const media = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: "user", width: { ideal: 640 }, height: { ideal: 480 } },
        audio: false,
      });
      if (cameraAttempt.current !== attempt) {
        media.getTracks().forEach((track) => track.stop());
        return;
      }
      streamRef.current = media;
      video.srcObject = media;
      await video.play();
      if (cameraAttempt.current !== attempt) return;
      const recognizer = new SignalCareRecognizer({
        modelUrl: "/models/sign_classifier_pruned_int8.onnx",
        wasmPaths: "/ort/",
        landmarkOptions: { delegate: "CPU", wasmRoot: "/mediapipe-wasm" },
      });
      recognizer.onQuality((hint) => {
        if (cameraAttempt.current !== attempt) return;
        setQuality(hint);
        if (Date.now() < resultLockUntilRef.current) return;
        setRecognitionState(hint === "ok" ? "Ready — move your hands to sign" : hint === "too_dark" ? "More light is needed" : "Keep a hand in view");
      });
      recognizer.onFrame?.((event) => {
        if (cameraAttempt.current !== attempt) return;
        const canvas = canvasRef.current;
        if (canvas && videoRef.current) {
          drawLandmarksOverlay(canvas, videoRef.current, event);
        }
        const lConf = event.leftHandConfidence !== undefined ? Math.round(event.leftHandConfidence * 100) : undefined;
        const rConf = event.rightHandConfidence !== undefined ? Math.round(event.rightHandConfidence * 100) : undefined;
        const segFrames = event.segmentFrameCount ?? 0;
        const isClassifying = Boolean(event.isClassifying);
        const sig = `${event.leftHandDetected}-${event.rightHandDetected}-${event.poseDetected}-${event.segmentationState}-${segFrames}-${isClassifying}-${lConf ?? ""}-${rConf ?? ""}`;
        if (sig !== lastTelemetryRef.current) {
          lastTelemetryRef.current = sig;
          setDetectionStatus({
            leftHand: event.leftHandDetected,
            rightHand: event.rightHandDetected,
            pose: event.poseDetected,
            segmentationState: event.segmentationState,
            leftConfidence: lConf,
            rightConfidence: rConf,
            segmentFrameCount: segFrames,
            isClassifying,
          });
          if (event.segmentationState === "SIGNING") {
            resultLockUntilRef.current = 0;
            setRecognitionState("Movement detected — signing");
          } else if (isClassifying) {
            setRecognitionState("Analyzing captured sign...");
          } else if (event.quality === "ok" && Date.now() >= resultLockUntilRef.current) {
            setRecognitionState("Hand detected — ready for sign");
          }
        }
      });
      recognizer.onLivePredictions?.((top3, nextDecision) => {
        if (cameraAttempt.current !== attempt) return;
        setLivePredictions(top3);
        setLiveDecision(nextDecision);
      });
      recognizer.onCandidates((top3, nextDecision) => {
        if (cameraAttempt.current !== attempt) return;
        const actionable = top3
          .slice(0, nextDecision === "single" ? 1 : nextDecision === "top2" ? 2 : 3)
          .filter(({ sign }) => sign !== "NO-SIGN" && sign !== "UNKNOWN");
        resultLockUntilRef.current = Date.now() + 5000;
        setManualCaptureActive(false);
        setHasSignResult(true);
        setRawTopPredictions(top3);
        setLivePredictions(top3);
        setLiveDecision(nextDecision);
        setCandidates(actionable);
        setDecision(nextDecision);
        setRecognitionState(
          nextDecision !== "retry" && actionable.length > 0
            ? text.candidate
            : actionable.length > 0
              ? "Gesture analyzed — select a closest suggestion below or retry."
              : "Not enough hand movement captured. Move your hands clearly or try manual capture."
        );
      });
      recognizer.onError?.((err) => {
        if (cameraAttempt.current !== attempt) return;
        setCameraError(err.message || text.disconnect);
      });
      recognizerRef.current = recognizer;
      try {
        await recognizer.start(video);
      } finally {
        if (cameraAttempt.current !== attempt) recognizer.stop();
      }
      if (cameraAttempt.current !== attempt) return;
      resultLockUntilRef.current = 0;
      setHasSignResult(false);
      setRawTopPredictions([]);
      setLivePredictions([]);
      setLiveDecision("retry");
      setManualCaptureActive(false);
      setCameraActive(true);
      setCameraBusy(false);
    } catch (recognitionError) {
      if (cameraAttempt.current !== attempt) return;
      setCameraError(formatCameraError(recognitionError, text.disconnect));
      stopRecognition();
    }
  }

  function startManualCapture() {
    if (!recognizerRef.current) return;
    resultLockUntilRef.current = 0;
    setHasSignResult(false);
    setRawTopPredictions([]);
    setLivePredictions([]);
    setLiveDecision("retry");
    setCandidates([]);
    setDecision("retry");
    setManualCaptureActive(true);
    setRecognitionState("Manual sign capture active — perform sign, then click Analyze");
    recognizerRef.current.manualStart();
  }

  function finishManualCapture() {
    if (!recognizerRef.current) return;
    setManualCaptureActive(false);
    setRecognitionState("Analyzing captured sign...");
    recognizerRef.current.manualDone();
  }

  function resetSignResult() {
    resultLockUntilRef.current = 0;
    setHasSignResult(false);
    setRawTopPredictions([]);
    setLivePredictions([]);
    setLiveDecision("retry");
    setCandidates([]);
    setDecision("retry");
    setRecognitionState("Ready for another sign");
  }

  function stopRecognition() {
    releaseCamera();
    setCameraActive(false);
    setCameraBusy(false);
    setDetectionStatus(EMPTY_DETECTION_STATUS);
    setDecision("retry");
    setHasSignResult(false);
    setRawTopPredictions([]);
    setLivePredictions([]);
    setLiveDecision("retry");
    setManualCaptureActive(false);
    resultLockUntilRef.current = 0;
    setRecognitionState("Recognition stopped. Tap input remains available.");
    setCandidates([]);
  }

  async function acknowledge(card: InstructionCard, status: "understood" | "repeat") {
    try {
      await api.acknowledgeInstruction(sessionId!, card.id, status);
      const result = await enqueueEvent(sessionId!, "instruction.acknowledged", {
        cardId: card.id,
        status,
        acknowledgedAt: new Date().toISOString(),
      }, "patient");
      await reloadCards();
      if (result.syncError) setError(result.syncError);
    } catch (ackError) {
      setError(ackError instanceof Error ? ackError.message : "Could not send your acknowledgement.");
    }
  }

  const confirmedSlots = useMemo(() => slots.filter((slot) => slot.confirmed), [slots]);
  const unconfirmedSlots = useMemo(() => slots.filter((slot) => !slot.confirmed), [slots]);

  if (step === "login") {
    const authReason = (location.state as { authReason?: string } | null)?.authReason;
    return (
      <div className="login-page">
        <header className="simple-topbar"><Brand /><Link className="text-link" to="/patient">Back to welcome</Link></header>
        <main className="login-card panel">
          <div className="doctor-login-icon"><LockKeyhole size={24} /></div>
          <AuthForm
            role="patient"
            authReason={authReason}
            onAuthenticated={() => navigate("/patient/consent", { replace: true })}
          />
        </main>
        <footer className="login-footer"><Link to="/about">Prototype limitations and privacy</Link><span>Not validated for clinical use</span></footer>
      </div>
    );
  }

  if (step !== "welcome" && !isDemoMode && !getAuthToken()) {
    return <Navigate to="/patient/login" replace />;
  }

  if (step === "welcome") {
    return (
      <div className="kiosk-page kiosk-page--welcome">
        <KioskHeader online={online} pending={pending} syncError={syncError} language={language} setLanguage={setLanguage} />
        <main className="kiosk-welcome">
          <div className="welcome-icon"><Heart size={30} /></div>
          <span className="eyebrow">A PATIENT-LED PROTOTYPE</span>
          <h1>{text.welcome}</h1>
          <p>{text.welcomeText}</p>
          <div className="welcome-privacy"><ShieldCheck size={19} /><div><b>{text.privacy}</b><span>Camera use is optional. Manual input is always available.</span></div></div>
          {error && <Notice tone="critical">{error}</Notice>}
          <button className="button button--primary button--large kiosk-start" disabled={loading} onClick={() => void beginPatientAccess()}>
            {loading ? <LoaderCircle className="spin" size={18} /> : null}{text.start}<ArrowRight size={20} />
          </button>
          {error && <button className="button button--quiet" onClick={() => navigate("/patient/login")}>Sign in with a different account</button>}
          <DemoNotice />
          <p className="kiosk-disclaimer">Prototype only. Not validated for clinical use.</p>
        </main>
      </div>
    );
  }

  if (step === "consent") {
    return (
      <div className="kiosk-page">
        <KioskHeader online={online} pending={pending} syncError={syncError} language={language} setLanguage={setLanguage} />
        <main className="kiosk-step-shell">
          <button className="button button--quiet" onClick={() => navigate("/patient")}><ArrowLeft size={17} /> {text.back}</button>
          <section className="kiosk-consent panel">
            <div className="kiosk-step-icon"><LockKeyhole size={23} /></div>
            <span className="eyebrow">STEP 1 OF 3</span>
            <h1>{text.consentTitle}</h1>
            <p>{text.consentText}</p>
            <div className="camera-note"><Camera size={19} /><div><b>Camera is optional</b><span>You’ll be asked again before it starts. You can skip it and use touch controls.</span></div></div>
            <label className="consent-check">
              <input type="checkbox" checked={consent} onChange={(event) => setConsent(event.target.checked)} />
              <span>{text.consentCheck}</span>
            </label>
            {error && <Notice tone="critical">{error}</Notice>}
            <div className="kiosk-consent-actions">
              <button className="button button--primary button--large" disabled={!consent || loading} onClick={() => void beginSession()}>
                {loading ? <LoaderCircle className="spin" size={18} /> : null}{text.consentStart}<ArrowRight size={18} />
              </button>
              <button className="button button--quiet" onClick={() => navigate("/")}>{text.decline}</button>
            </div>
            <p className="kiosk-disclaimer">Synthetic demo only · Not for real patient care</p>
          </section>
        </main>
      </div>
    );
  }

  if (!sessionId) return <Navigate to="/patient" replace />;

  return (
    <div className="kiosk-page">
      <KioskHeader online={online} pending={pending} syncError={syncError} language={language} setLanguage={setLanguage} />
      <main className="kiosk-main container">
        <div className="kiosk-topline">
          <button className="button button--quiet" onClick={() => navigate(step === "intake" ? "/patient/consent" : "/patient/intake")}><ArrowLeft size={17} /> {text.back}</button>
          <div className="kiosk-progress" aria-label="Patient intake progress">
            {["intake", "review", "waiting"].map((item, index) => (
              <span className={item === step ? "current" : ["intake", "review", "waiting"].indexOf(step) > index ? "complete" : ""} key={item}>
                <i>{["intake", "review", "waiting"].indexOf(step) > index ? <Check size={12} /> : index + 1}</i>{item === "intake" ? "Share" : item === "review" ? "Review" : "Wait"}
              </span>
            ))}
          </div>
          <ConnectionStatus status={socketStatus} />
        </div>

        {error && <Notice tone={error.includes("Offline") || error.includes("offline") ? "warning" : "critical"}>{error}</Notice>}
        {syncError && <Notice tone="warning">{syncError}</Notice>}

        {step === "intake" && (
          <>
            <div className="kiosk-heading">
              <span className="eyebrow">STEP 2 OF 3 · YOUR WORDS, YOUR CHOICE</span>
              <h1>{text.intakeTitle}</h1><p>{text.intakeText}</p>
            </div>
            <div className="kiosk-grid">
              <section className="kiosk-input-panel panel">
                <div className="panel-title"><span className="kiosk-step-icon"><Hand size={21} /></span><div><h2>{text.chooseSymptom}</h2><p>{text.symptomHelp}</p></div></div>
                <div className="symptom-picker">
                  {Object.entries(LABELS).map(([key, label]) => (
                    <button
                      type="button"
                      className={`symptom-option${symptomChoice === key ? " selected" : ""}`}
                      onClick={() => setSymptomChoice(key)}
                      key={key}
                    >
                      <span className="symptom-option-icon">{key === "HELP" ? <CircleHelp size={20} /> : key === "PAIN" ? <Heart size={20} /> : <MessageCircle size={20} />}</span>
                      <span>{label[language]}</span>
                      {symptomChoice === key && <CheckCircle2 size={17} className="selected-check" />}
                    </button>
                  ))}
                </div>
                {symptomChoice === "OTHER" && (
                  <label className="field-label">Tell us in your own words
                    <input className="text-input" value={detailValue} onChange={(event) => setDetailValue(event.target.value)} maxLength={240} placeholder="Optional" />
                  </label>
                )}
                <button
                  type="button"
                  className="button button--primary button--wide"
                  disabled={!symptomChoice || (symptomChoice === "OTHER" && !detailValue.trim())}
                  onClick={() => void createSuggestion("symptom", symptomChoice === "OTHER" ? detailValue.trim() : symptomChoice, "tap", 1)}
                >{text.addManual}<ArrowRight size={17} /></button>

                <div className="panel-divider" />
                <h3 className="subsection-title">{text.details}</h3>
                <div className="detail-entry">
                  <label className="field-label">Detail type
                    <select className="text-input" value={detailName} onChange={(event) => setDetailName(event.target.value)}>
                      <option value="location">Location</option>
                      <option value="severity">Severity (1–5)</option>
                      <option value="duration">Duration</option>
                      <option value="associated_symptom">Another symptom</option>
                      <option value="history">Relevant history</option>
                      <option value="allergy">Allergy</option>
                    </select>
                  </label>
                  <label className="field-label">Your answer
                    {detailName === "location" ? (
                      <select className="text-input" value={detailValue} onChange={(event) => setDetailValue(event.target.value)}>
                        <option value="">Choose if you want</option><option value="chest">Chest</option><option value="stomach">Stomach</option><option value="head">Head</option><option value="back">Back</option><option value="other">Another place</option>
                      </select>
                    ) : detailName === "severity" ? (
                      <select className="text-input" value={detailValue} onChange={(event) => setDetailValue(event.target.value)}>
                        <option value="">Choose a number</option>{[1, 2, 3, 4, 5].map((n) => <option value={n} key={n}>{n}</option>)}
                      </select>
                    ) : (
                      <input className="text-input" value={detailValue} onChange={(event) => setDetailValue(event.target.value)} maxLength={240} placeholder="Leave blank if unanswered" />
                    )}
                  </label>
                  <button className="button button--secondary button--wide" disabled={!detailValue.trim()} onClick={() => void createSuggestion(detailName, detailValue.trim(), "tap", 1)}>Add this answer <ArrowRight size={16} /></button>
                </div>
              </section>

              <section className="recognition-panel panel">
                <div className="panel-title"><span className="kiosk-step-icon"><Camera size={21} /></span><div><h2>Optional sign recognition</h2><p>{text.cameraLocal}</p></div></div>
                <div className="camera-stage" hidden={!cameraActive && !cameraBusy}>
                  <video ref={videoRef} className="camera-video" autoPlay muted playsInline aria-label="Your camera preview, processed on this device" />
                  <canvas ref={canvasRef} className="camera-overlay" data-testid="landmark-canvas" aria-hidden="true" />
                  {cameraBusy && !cameraActive && (
                    <div className="camera-loading" role="status"><LoaderCircle className="spin" size={18} /><span>{text.processing}</span></div>
                  )}
                </div>
                {!cameraActive ? (
                  <div className="recognition-off">
                    {!cameraBusy && <div className="camera-placeholder"><Camera size={30} /><span>Camera is off</span></div>}
                    {cameraError && <Notice tone="warning">{cameraError}</Notice>}
                    <button className="button button--secondary button--wide" onClick={() => void startRecognition()} disabled={cameraBusy}>
                      {cameraBusy ? <LoaderCircle className="spin" size={17} /> : <Camera size={17} />}{text.camera}
                    </button>
                    <p className="privacy-caption"><LockKeyhole size={14} /> Video is processed locally and never sent to the server.</p>
                  </div>
                ) : (
                  <div className="recognition-live">
                    <div id="live-predictions" className="live-predictions-card" aria-live="polite">
                      <h4>Live AI Predictions (Top 3)</h4>
                      <div id="pred-1" className="live-pred-row live-pred-row--top">
                        {livePredictions[0]
                          ? `1. ${formatLiveSignLabel(livePredictions[0].sign, language)} (${(livePredictions[0].p * 100).toFixed(1)}%)`
                          : "1. Waiting for data... (0.0%)"}
                      </div>
                      <div id="pred-2" className="live-pred-row">
                        {livePredictions[1]
                          ? `2. ${formatLiveSignLabel(livePredictions[1].sign, language)} (${(livePredictions[1].p * 100).toFixed(1)}%)`
                          : "2. --- (0.0%)"}
                      </div>
                      <div id="pred-3" className="live-pred-row">
                        {livePredictions[2]
                          ? `3. ${formatLiveSignLabel(livePredictions[2].sign, language)} (${(livePredictions[2].p * 100).toFixed(1)}%)`
                          : "3. --- (0.0%)"}
                      </div>
                      <div
                        id="confidence-gate"
                        className="live-confidence-gate"
                        style={{ display: livePredictions.length > 0 && liveDecision === "retry" ? "block" : "none" }}
                      >
                        Low Confidence: Please Retry
                      </div>
                    </div>
                    <div className="recognition-state" role="status"><span className={`quality-dot quality-dot--${quality}`} /><span>{recognitionState}</span></div>
                    <div className="detection-telemetry" aria-label="Live landmark detection status">
                      <StatusTag tone="green">Camera active</StatusTag>
                      <StatusTag tone={detectionStatus.leftHand ? "green" : "amber"}>
                        Left hand: {detectionStatus.leftHand ? (detectionStatus.leftConfidence !== undefined ? `${detectionStatus.leftConfidence}%` : "Detected") : "Not in view"}
                      </StatusTag>
                      <StatusTag tone={detectionStatus.rightHand ? "green" : "amber"}>
                        Right hand: {detectionStatus.rightHand ? (detectionStatus.rightConfidence !== undefined ? `${detectionStatus.rightConfidence}%` : "Detected") : "Not in view"}
                      </StatusTag>
                      <StatusTag tone={detectionStatus.pose ? "blue" : "amber"}>
                        Pose: {detectionStatus.pose ? "Tracked" : "Not in view"}
                      </StatusTag>
                      {(manualCaptureActive || detectionStatus.segmentationState === "SIGNING") && (
                        <StatusTag tone="blue">
                          Capturing sign{detectionStatus.segmentFrameCount > 0 ? `: ${detectionStatus.segmentFrameCount} frames` : "..."}
                        </StatusTag>
                      )}
                      {detectionStatus.isClassifying && (
                        <StatusTag tone="blue">Analyzing sign...</StatusTag>
                      )}
                    </div>
                    {cameraError && <Notice tone="warning">{cameraError}</Notice>}
                    {candidates.length > 0 && decision !== "retry" && (
                      <div className="candidate-list">
                        <b>{text.candidate}</b>
                        {candidates.map((candidate) => (
                          <button key={candidate.sign} className="candidate-choice" onClick={() => void createSuggestion("symptom", candidate.sign, "sign", candidate.p)}>
                            <span>{LABELS[candidate.sign]?.[language] ?? candidate.sign}</span><small>{Math.round(candidate.p * 100)}% model confidence · experimental</small><ArrowRight size={16} />
                          </button>
                        ))}
                      </div>
                    )}
                    {hasSignResult && decision === "retry" && (
                      <div className="recognition-low-confidence" role="region" aria-label="Captured sign low confidence predictions">
                        <b>Sign analyzed — low confidence</b>
                        <p>Model confidence was too low to auto-suggest a symptom. Review the top predictions below, retry signing, or choose manually on the left.</p>
                        {rawTopPredictions.length > 0 && (
                          <ul className="prediction-readout">
                            {rawTopPredictions.map((pred) => (
                              <li key={pred.sign}>
                                <span>{formatLiveSignLabel(pred.sign, language)}</span>
                                <span>{Math.round(pred.p * 100)}%</span>
                              </li>
                            ))}
                          </ul>
                        )}
                      </div>
                    )}
                    <div className="capture-controls">
                      {manualCaptureActive || detectionStatus.segmentationState === "SIGNING" ? (
                        <button type="button" className="button button--primary button--wide" onClick={finishManualCapture}>
                          Analyze captured sign now
                        </button>
                      ) : detectionStatus.leftHand || detectionStatus.rightHand ? (
                        <div className="capture-controls-split">
                          <button type="button" className="button button--primary" onClick={finishManualCapture}>
                            Analyze gesture now
                          </button>
                          <button type="button" className="button button--secondary" onClick={startManualCapture}>
                            Start manual capture
                          </button>
                        </div>
                      ) : (
                        <button type="button" className="button button--secondary button--wide" onClick={startManualCapture}>
                          Start sign capture (manual)
                        </button>
                      )}
                    </div>
                    {!hasSignResult && (
                      <p className="recognition-guide">
                        Perform a gesture in front of the camera and pause briefly, or tap <strong>Analyze gesture now</strong> / <strong>Start sign capture</strong> to get suggestions.
                      </p>
                    )}
                    {hasSignResult && decision === "retry" && (
                      <button type="button" className="button button--secondary button--wide" onClick={resetSignResult}>
                        <RotateCcw size={16} />{text.retry}
                      </button>
                    )}
                    <p className="privacy-caption"><LockKeyhole size={14} /> No video is uploaded or saved.</p>
                    <button className="button button--quiet button--wide" onClick={stopRecognition}>Stop camera</button>
                    <Notice tone="warning">{text.modelCaution}</Notice>
                  </div>
                )}
              </section>
            </div>

            <section className="suggestion-list panel">
              <div className="panel-title panel-title--between"><div><span className="eyebrow">YOUR CONTROL</span><h2>{text.savedDetails}</h2></div><StatusTag tone="blue">{confirmedSlots.length} confirmed</StatusTag></div>
              {slots.length === 0 ? (
                <EmptyState title={text.noSuggestions}>{text.noSuggestionsText}</EmptyState>
              ) : (
                <div className="suggestion-rows">
                  {slots.map((slot) => (
                    <article className={`suggestion-row${slot.confirmed ? " suggestion-row--confirmed" : ""}`} key={slot.id}>
                      <div className="suggestion-symbol">{slot.name === "symptom" ? <Heart size={18} /> : <MessageCircle size={18} />}</div>
                      <div className="suggestion-content">
                        <div className="suggestion-main"><strong>{slot.name === "symptom" ? (LABELS[String(slot.value)]?.[language] ?? String(slot.value)) : fieldLabel(slot.name)}</strong><StatusTag tone={slot.confirmed ? "green" : "amber"}>{slot.confirmed ? text.confirmed : text.unconfirmed}</StatusTag></div>
                        <span className="suggestion-provenance">{slot.source === "sign" ? "Sign suggestion · Patient review required" : "Tap input"}{slot.source === "sign" ? ` · ${Math.round(slot.confidence * 100)}% model confidence` : ""}</span>
                        {editingId === slot.id && (
                          <div className="correction-controls"><input className="text-input" value={editingValue} onChange={(event) => setEditingValue(event.target.value)} aria-label="Correct this detail" /><button className="button button--small button--primary" onClick={() => void correctSlot(slot)}>Confirm correction</button><button className="button button--small button--quiet" onClick={() => setEditingId(null)}>Cancel</button></div>
                        )}
                      </div>
                      <div className="suggestion-actions">
                        {!slot.confirmed && <button className="button button--small button--primary" onClick={() => void confirmSlot(slot)}><Check size={15} />{text.confirm}</button>}
                        <button className="icon-button" aria-label={`${text.correct} ${String(slot.value)}`} onClick={() => { setEditingId(slot.id); setEditingValue(String(slot.value)); }}><RotateCcw size={16} /></button>
                        <button className="icon-button icon-button--danger" aria-label={`${text.remove} ${String(slot.value)}`} onClick={() => void removeSlot(slot.id)}><Trash2 size={16} /></button>
                      </div>
                    </article>
                  ))}
                </div>
              )}
              <div className="suggestion-footer">
                <span>{text.unanswered}: location, severity, duration and history may be left blank.</span>
                <button className="button button--primary" onClick={() => navigate("/patient/review")}>{text.review}<ArrowRight size={17} /></button>
              </div>
            </section>
          </>
        )}

        {step === "review" && (
          <section className="patient-review panel">
            <div className="kiosk-heading kiosk-heading--compact"><span className="eyebrow">STEP 3 OF 3 · FINAL REVIEW</span><h1>{text.reviewTitle}</h1><p>Only items you confirm appear in the confirmed summary.</p></div>
            <div className="review-grid">
              <ReviewColumn title={text.confirmed} tone="green" slots={confirmedSlots} language={language} />
              <ReviewColumn title={text.unconfirmed} tone="amber" slots={unconfirmedSlots} language={language} />
            </div>
            {slots.length === 0 && <Notice tone="info">You have not added any information. You can still submit an empty intake or go back to add details.</Notice>}
            <div className="final-review-check">
              <label className="consent-check"><input type="checkbox" checked={finalReviewConfirmed} onChange={(event) => setFinalReviewConfirmed(event.target.checked)} /><span>{text.finalConfirm}</span></label>
              <span className="kiosk-disclaimer">Unconfirmed suggestions remain clearly marked and are excluded from confirmed clinical facts.</span>
            </div>
            <div className="review-actions">
              <button className="button button--secondary button--large" onClick={() => navigate("/patient/intake")}><ArrowLeft size={17} />{text.back}</button>
              <button className="button button--primary button--large" disabled={!finalReviewConfirmed || loading} onClick={() => { setLoading(true); void finalizeIntake().finally(() => setLoading(false)); }}>
                {loading ? <LoaderCircle className="spin" size={17} /> : null}{text.submit}<ArrowRight size={17} />
              </button>
            </div>
          </section>
        )}

        {step === "waiting" && (
          <section className="waiting-panel panel">
            <div className="waiting-illustration"><CheckCircle2 size={44} /></div>
            <span className="eyebrow">PATIENT INTAKE</span>
            <h1>{text.sentTitle}</h1>
            <p>{pending > 0 ? text.disconnected : text.sentText}</p>
            <div className="waiting-summary">
              <span><CheckCircle2 size={16} />{confirmedSlots.length} details confirmed</span>
              <span><CircleHelp size={16} />{unconfirmedSlots.length} not confirmed</span>
              {session && <span><span className="session-id-short">Session</span>{session.id.slice(0, 8)}</span>}
            </div>
            <div className="waiting-controls">
              <ConnectionStatus status={socketStatus} />
              <NetworkStatus online={online} pending={pending} syncError={syncError} />
            </div>
            {cards.length > 0 && <div className="patient-instructions-link"><h2>{text.instructions}</h2><Link className="button button--primary" to="/patient/instructions">View instructions <ArrowRight size={16} /></Link></div>}
            <Link to="/" className="text-link">Return to home</Link>
          </section>
        )}

        {step === "instructions" && (
          <section className="patient-instructions panel">
            <div className="kiosk-heading kiosk-heading--compact"><span className="eyebrow">DOCTOR-APPROVED</span><h1>{text.instructions}</h1><p>These cards were approved by your doctor. Choose “Repeat” if you would like to see or review them again.</p></div>
            {cards.length === 0 ? (
              <EmptyState title="No approved instructions yet">Your care team has not sent an approved card to this session.</EmptyState>
            ) : cards.map((card) => (
              <article className="patient-card" key={card.id}>
                <div className="patient-card-icon"><MessageCircle size={24} /></div>
                <div><StatusTag tone="green">Doctor approved</StatusTag><h2>{formatCard(card)}</h2><p>{String(card.params.text ?? card.sourceSpan)}</p></div>
                <div className="patient-card-actions">
                  <button className="button button--primary button--large" onClick={() => void acknowledge(card, "understood")}><CheckCircle2 size={20} />{text.understood}</button>
                  <button className="button button--secondary button--large" onClick={() => void acknowledge(card, "repeat")}><RotateCcw size={20} />{text.repeat}</button>
                </div>
                {card.acknowledgementStatus && <p className="ack-status" role="status">{card.acknowledgementStatus === "understood" ? "Acknowledged as understood" : "Repeat requested"}</p>}
              </article>
            ))}
            <button className="button button--secondary" onClick={() => navigate("/patient/waiting")}><ArrowLeft size={16} />{text.back}</button>
          </section>
        )}
      </main>
      <footer className="kiosk-footer"><span><ShieldCheck size={14} /> Patient-controlled · Camera optional · Not for clinical use</span><Link to="/about">About this prototype</Link></footer>
    </div>
  );
}

function KioskHeader({
  online,
  pending,
  syncError,
  language,
  setLanguage,
}: {
  online: boolean;
  pending: number;
  syncError: string;
  language: "en" | "hi";
  setLanguage: (language: "en" | "hi") => void;
}) {
  return (
    <header className="kiosk-header">
      <Brand />
      <div className="kiosk-header-right">
        <NetworkStatus online={online} pending={pending} syncError={syncError} />
        <label className="language-select"><span className="sr-only">Interface language</span><Volume2 size={15} /><select value={language} onChange={(event) => setLanguage(event.target.value as "en" | "hi")}><option value="en">English</option><option value="hi">हिन्दी</option></select></label>
      </div>
    </header>
  );
}

function ReviewColumn({
  title,
  tone,
  slots,
  language,
}: {
  title: string;
  tone: "green" | "amber";
  slots: ClinicalSlot[];
  language: "en" | "hi";
}) {
  return (
    <section className="review-column">
      <div className="review-column-title"><StatusTag tone={tone}>{title}</StatusTag><span>{slots.length}</span></div>
      {slots.length === 0 ? <p className="review-empty">Nothing in this section.</p> : slots.map((slot) => (
        <div className="review-item" key={slot.id}>
          <strong>{slot.name === "symptom" ? (LABELS[String(slot.value)]?.[language] ?? String(slot.value)) : fieldLabel(slot.name)}</strong>
          {slot.name !== "symptom" && <span>{String(slot.value)}</span>}
          <small>{slot.source === "sign" ? "Sign suggestion" : "Tap input"}{slot.source === "sign" ? ` · ${Math.round(slot.confidence * 100)}%` : ""}</small>
        </div>
      ))}
    </section>
  );
}

function formatLiveSignLabel(sign: string, language: "en" | "hi"): string {
  if (sign === "NO-SIGN") return language === "hi" ? "विराम (NO-SIGN)" : "Rest (NO-SIGN)";
  if (sign === "UNKNOWN") return language === "hi" ? "अज्ञात (UNKNOWN)" : "Unrecognized (UNKNOWN)";
  const localized = LABELS[sign]?.[language];
  return localized ? `${localized} (${sign})` : sign;
}

function fieldLabel(name: string): string {
  return ({
    location: "Location",
    severity: "Severity",
    duration: "Duration",
    associated_symptom: "Associated symptom",
    history: "Relevant history",
    allergy: "Allergy",
    medication: "Medication",
    symptom: "Symptom",
  } as Record<string, string>)[name] ?? name;
}

function formatCard(card: InstructionCard): string {
  if (card.type === "MEDICATION") return "Medication instruction";
  if (card.type === "FOLLOW_UP") return "Follow-up";
  return card.type.replaceAll("_", " ").toLowerCase().replace(/^\w/, (letter) => letter.toUpperCase());
}
