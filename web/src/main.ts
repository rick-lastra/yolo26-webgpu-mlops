import "./styles.css";
import { COCO_LABELS } from "./cocoLabels";
import {
  createYoloEngine,
  INPUT_SIZE,
  runInference,
  type Detection,
  type YoloEngine,
} from "./yolo";

const MODEL_URL = "./models/yolo26n_fp32.onnx";

const statusBadge = document.getElementById("status-badge") as HTMLSpanElement;
const imageInput = document.getElementById("image-input") as HTMLInputElement;
const webcamBtn = document.getElementById("webcam-btn") as HTMLButtonElement;
const confSlider = document.getElementById("conf-slider") as HTMLInputElement;
const confValue = document.getElementById("conf-value") as HTMLElement;
const metricBackend = document.getElementById("metric-backend") as HTMLElement;
const metricLatency = document.getElementById("metric-latency") as HTMLElement;
const metricFps = document.getElementById("metric-fps") as HTMLElement;
const metricCount = document.getElementById("metric-count") as HTMLElement;
const canvas = document.getElementById("output-canvas") as HTMLCanvasElement;
const video = document.getElementById("webcam-video") as HTMLVideoElement;
const errorBox = document.getElementById("error-box") as HTMLParagraphElement;

const ctx = canvas.getContext("2d", { willReadFrequently: true });
let engine: YoloEngine | null = null;
let stream: MediaStream | null = null;
let runningWebcam = false;
let lastImage: HTMLImageElement | null = null;

function showError(message: string): void {
  errorBox.textContent = message;
  errorBox.hidden = false;
}

function clearError(): void {
  errorBox.textContent = "";
  errorBox.hidden = true;
}

function drawDetections(detections: Detection[]): void {
  if (!ctx) return;
  ctx.lineWidth = 2;
  ctx.font = "14px system-ui, sans-serif";

  for (const det of detections) {
    const label = COCO_LABELS[det.classId] ?? `class_${det.classId}`;
    const text = `${label} ${(det.confidence * 100).toFixed(0)}%`;
    const w = det.x2 - det.x1;
    const h = det.y2 - det.y1;

    ctx.strokeStyle = "#38bdf8";
    ctx.strokeRect(det.x1, det.y1, w, h);

    const textWidth = ctx.measureText(text).width;
    const labelY = Math.max(0, det.y1 - 20);
    ctx.fillStyle = "#38bdf8";
    ctx.fillRect(det.x1, labelY, textWidth + 10, 20);

    ctx.fillStyle = "#0b1120";
    ctx.fillText(text, det.x1 + 5, labelY + 15);
  }
}

async function detectFrame(source: HTMLImageElement | HTMLVideoElement): Promise<void> {
  if (!engine || !ctx) return;

  ctx.drawImage(source, 0, 0, INPUT_SIZE, INPUT_SIZE);
  const imageData = ctx.getImageData(0, 0, INPUT_SIZE, INPUT_SIZE);
  const threshold = Number(confSlider.value);

  const { detections, latencyMs } = await runInference(engine, imageData, threshold);
  drawDetections(detections);

  metricLatency.textContent = `${latencyMs.toFixed(1)} ms`;
  metricFps.textContent = latencyMs > 0 ? (1000 / latencyMs).toFixed(1) : "—";
  metricCount.textContent = String(detections.length);
}

async function webcamLoop(): Promise<void> {
  if (!runningWebcam) return;
  try {
    await detectFrame(video);
  } catch (err) {
    showError(`Error en frame de webcam: ${String(err)}`);
    stopWebcam();
    return;
  }
  requestAnimationFrame(() => {
    void webcamLoop();
  });
}

function stopWebcam(): void {
  runningWebcam = false;
  if (stream) {
    for (const track of stream.getTracks()) track.stop();
    stream = null;
  }
  webcamBtn.textContent = "Iniciar webcam";
}

async function toggleWebcam(): Promise<void> {
  if (runningWebcam) {
    stopWebcam();
    return;
  }
  try {
    clearError();
    stream = await navigator.mediaDevices.getUserMedia({ video: { facingMode: "environment" } });
    video.srcObject = stream;
    await video.play();
    runningWebcam = true;
    webcamBtn.textContent = "Detener webcam";
    void webcamLoop();
  } catch (err) {
    showError(`No se pudo acceder a la cámara: ${String(err)}`);
  }
}

async function init(): Promise<void> {
  try {
    engine = await createYoloEngine(MODEL_URL);
    metricBackend.textContent = engine.backend.toUpperCase();
    statusBadge.textContent = `Listo (${engine.backend.toUpperCase()})`;
    statusBadge.classList.add("ready");
    webcamBtn.disabled = false;
  } catch (err) {
    statusBadge.textContent = "Error al cargar";
    showError(
      `No se pudo cargar ${MODEL_URL}. Verifica que copiaste el modelo a web/public/models/. Detalle: ${String(err)}`
    );
  }
}

confSlider.addEventListener("input", () => {
  confValue.textContent = Number(confSlider.value).toFixed(2);
  if (!runningWebcam && lastImage) {
    void detectFrame(lastImage);
  }
});

imageInput.addEventListener("change", () => {
  const file = imageInput.files?.[0];
  if (!file) return;
  stopWebcam();
  clearError();

  const img = new Image();
  img.onload = () => {
    lastImage = img;
    void detectFrame(img);
    URL.revokeObjectURL(img.src);
  };
  img.src = URL.createObjectURL(file);
});

webcamBtn.addEventListener("click", () => {
  void toggleWebcam();
});

void init();