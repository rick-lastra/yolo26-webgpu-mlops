"""Validación de contrato I/O y paridad de salida para modelos YOLO26 en ONNX."""

from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from PIL import Image

logger = logging.getLogger(__name__)


def preprocess_image(
    image_path: Path | None, imgsz: int = 640, dtype: str = "float32"
) -> np.ndarray:
    """Prepara una imagen (o ruido determinístico) con shape (1, 3, H, W) en RGB [0, 1]."""
    if image_path is not None and image_path.is_file():
        img = Image.open(image_path).convert("RGB").resize((imgsz, imgsz))
        arr = np.asarray(img, dtype=np.float32) / 255.0
    else:
        rng = np.random.default_rng(42)
        arr = rng.random((imgsz, imgsz, 3), dtype=np.float32)

    chw = np.transpose(arr, (2, 0, 1))
    batch = np.expand_dims(chw, axis=0)
    if dtype == "tensor(float16)":
        return batch.astype(np.float16)
    return batch.astype(np.float32)


def validate_output_shape(output_shape: tuple[int, ...], nms_free: bool = True) -> bool:
    """Valida que la forma de output0 coincida con el modo esperado."""
    if nms_free:
        return len(output_shape) == 3 and output_shape[0] == 1 and output_shape[2] == 6
    return len(output_shape) == 3 and output_shape[0] == 1


def extract_top_detections(
    output: np.ndarray,
    conf_threshold: float = 0.25,
) -> list[dict[str, float | int]]:
    """Filtra detecciones end-to-end (1, N, 6) -> [x1, y1, x2, y2, conf, cls]."""
    if output.ndim != 3 or output.shape[2] != 6:
        raise ValueError(f"Se esperaba shape (1, N, 6), se recibió {output.shape}")

    rows = output[0]
    mask = rows[:, 4] >= conf_threshold
    filtered = rows[mask]

    detections: list[dict[str, float | int]] = []
    for box in filtered:
        detections.append(
            {
                "x1": round(float(box[0]), 2),
                "y1": round(float(box[1]), 2),
                "x2": round(float(box[2]), 2),
                "y2": round(float(box[3]), 2),
                "confidence": round(float(box[4]), 4),
                "class_id": int(box[5]),
            }
        )
    detections.sort(key=lambda item: float(item["confidence"]), reverse=True)
    return detections


def run_validation(
    onnx_path: Path,
    image_path: Path | None = None,
    imgsz: int = 640,
    conf_threshold: float = 0.25,
    runs: int = 10,
) -> dict[str, Any]:
    """Ejecuta validación de contrato I/O y benchmark básico en CPU."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"No se encontró el modelo ONNX: {onnx_path}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    input_meta = session.get_inputs()[0]
    input_tensor = preprocess_image(image_path=image_path, imgsz=imgsz, dtype=input_meta.type)

    # Warmup
    outputs = session.run(None, {input_meta.name: input_tensor})
    out0 = outputs[0]

    nms_free = validate_output_shape(tuple(out0.shape), nms_free=True)
    if not nms_free:
        logger.warning("La salida %s no coincide con formato NMS-free (1, N, 6).", out0.shape)

    latencies_ms: list[float] = []
    for _ in range(max(1, runs)):
        start = time.perf_counter()
        session.run(None, {input_meta.name: input_tensor})
        latencies_ms.append((time.perf_counter() - start) * 1000.0)

    detections = extract_top_detections(out0, conf_threshold=conf_threshold) if nms_free else []

    report = {
        "model": onnx_path.name,
        "input_name": input_meta.name,
        "input_shape": list(input_tensor.shape),
        "input_type": input_meta.type,
        "output_shape": list(out0.shape),
        "is_nms_free_format": nms_free,
        "avg_latency_ms_cpu": round(float(np.mean(latencies_ms)), 2),
        "p95_latency_ms_cpu": round(float(np.percentile(latencies_ms, 95)), 2),
        "num_detections": len(detections),
        "top_detections": detections[:5],
    }
    return report


def parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI."""
    parser = argparse.ArgumentParser(description="Valida un modelo YOLO26 ONNX.")
    parser.add_argument("--model", type=Path, required=True, help="Ruta al archivo .onnx")
    parser.add_argument("--image", type=Path, default=None, help="Imagen opcional de prueba")
    parser.add_argument("--imgsz", type=int, default=640, help="Tamaño de entrada cuadrado")
    parser.add_argument("--conf", type=float, default=0.25, help="Umbral de confianza")
    parser.add_argument("--runs", type=int, default=10, help="Iteraciones de benchmark en CPU")
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    report = run_validation(
        onnx_path=args.model,
        image_path=args.image,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        runs=args.runs,
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
