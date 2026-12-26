#!/usr/bin/env bash
set -euo pipefail

echo "[1/6] Exportando YOLO26n a ONNX FP32 (nms=False)..."
python -m cv_mlops.export --precision fp32

echo "[2/6] Validando contrato I/O y benchmark en CPU..."
python -m cv_mlops.validate_onnx --model models/yolo26n_fp32.onnx --runs 10

echo "[3/6] Registrando benchmarks en MLflow..."
python -m cv_mlops.benchmark_mlflow --tracking-uri sqlite:///mlflow.db --runs 10

echo "[4/6] Ejecutando Quality Gate del artefacto ONNX..."
python -m cv_mlops.quality_gate

echo "[5/6] Copiando modelo ONNX hacia web/public/models/..."
mkdir -p web/public/models
cp models/yolo26n_fp32.onnx web/public/models/yolo26n_fp32.onnx

echo "[6/6] Compilando aplicación web estática (Vite + TypeScript)..."
cd web
npm run build
cd ..

echo "Pipeline completado correctamente."