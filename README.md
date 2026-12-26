# `yolo26-webgpu-mlops`

Pipeline end-to-end de **Visión Computacional y MLOps** que exporta **YOLO26** (`nms=False`, detección *end-to-end*) a **ONNX**, valida el artefacto con **MLflow** y un **Quality Gate** automatizado, y sirve la inferencia **100% en el navegador** mediante **ONNX Runtime Web + WebGPU** (con fallback automático a WASM) sobre **GitHub Pages**. El objetivo es demostrar un ciclo completo de ingeniería ML —exportación reproducible, calidad de código, tracking, validación y entrega web sin costo de servidores GPU.

---

## Arquitectura del sistema

```text
  YOLO26n (.pt)
        │
        ▼ (src/cv_mlops/export.py, configs/export.yaml)
  ONNX FP32 (nms=False)  ──►  models/model_metadata.json
        │
        ▼ (src/cv_mlops/validate_onnx.py)
  Validación de contrato I/O (1, 1000, 6) + benchmark CPU
        │
        ▼ (src/cv_mlops/benchmark_mlflow.py)
  MLflow Tracking (sqlite:///mlflow.db)  ──►  docs/benchmark_report.json
        │
        ▼ (src/cv_mlops/quality_gate.py, configs/quality_gate.yaml)
  Quality Gate automatizado (tamaño, latencia, NMS-free)
        │
        ▼ (web/ — Vite + TypeScript + coi-serviceworker)
  ONNX Runtime Web (WebGPU / WASM fallback) en navegador / GitHub Pages