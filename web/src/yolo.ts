import * as ort from "onnxruntime-web";

export const INPUT_SIZE = 640;

export interface Detection {
  x1: number;
  y1: number;
  x2: number;
  y2: number;
  confidence: number;
  classId: number;
}

export interface YoloEngine {
  session: ort.InferenceSession;
  backend: "webgpu" | "wasm";
  inputName: string;
  outputName: string;
}

export async function createYoloEngine(modelUrl: string): Promise<YoloEngine> {
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.proxy = false;
  ort.env.wasm.wasmPaths = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/";

  const hasWebGPU = "gpu" in navigator && Boolean(navigator.gpu);
  if (hasWebGPU) {
    try {
      const session = await ort.InferenceSession.create(modelUrl, {
        executionProviders: ["webgpu"],
        graphOptimizationLevel: "all",
      });
      return {
        session,
        backend: "webgpu",
        inputName: session.inputNames[0],
        outputName: session.outputNames[0],
      };
    } catch (err) {
      console.warn("WebGPU no pudo inicializar el modelo, usando fallback WASM:", err);
    }
  }

  const session = await ort.InferenceSession.create(modelUrl, {
    executionProviders: ["wasm"],
    graphOptimizationLevel: "all",
  });
  return {
    session,
    backend: "wasm",
    inputName: session.inputNames[0],
    outputName: session.outputNames[0],
  };
}

export function imageDataToTensor(imageData: ImageData): ort.Tensor {
  const { data, width, height } = imageData;
  const planeSize = width * height;
  const floatData = new Float32Array(3 * planeSize);

  for (let i = 0; i < planeSize; i++) {
    const base = i * 4;
    floatData[i] = data[base] / 255.0;
    floatData[planeSize + i] = data[base + 1] / 255.0;
    floatData[2 * planeSize + i] = data[base + 2] / 255.0;
  }

  return new ort.Tensor("float32", floatData, [1, 3, height, width]);
}

export function parseEndToEndDetections(
  output: ort.Tensor,
  confThreshold: number
): Detection[] {
  const raw = output.data as Float32Array;
  const dims = output.dims; // esperado: [1, N, 6]
  if (dims.length !== 3 || dims[2] !== 6) {
    throw new Error(`Formato de salida inesperado: [${dims.join(", ")}]. Se esperaba [1, N, 6].`);
  }

  const numRows = dims[1];
  const detections: Detection[] = [];

  for (let i = 0; i < numRows; i++) {
    const offset = i * 6;
    const confidence = raw[offset + 4];
    if (confidence < confThreshold) continue;

    detections.push({
      x1: raw[offset],
      y1: raw[offset + 1],
      x2: raw[offset + 2],
      y2: raw[offset + 3],
      confidence,
      classId: Math.round(raw[offset + 5]),
    });
  }

  detections.sort((a, b) => b.confidence - a.confidence);
  return detections;
}

export async function runInference(
  engine: YoloEngine,
  imageData: ImageData,
  confThreshold: number
): Promise<{ detections: Detection[]; latencyMs: number }> {
  const tensor = imageDataToTensor(imageData);
  const start = performance.now();
  const outputs = await engine.session.run({ [engine.inputName]: tensor });
  const latencyMs = performance.now() - start;

  const out0 = outputs[engine.outputName];
  const detections = parseEndToEndDetections(out0, confThreshold);
  return { detections, latencyMs };
}