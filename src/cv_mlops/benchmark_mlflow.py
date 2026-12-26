"""Benchmarking multi-artefacto ONNX con tracking en MLflow."""

from __future__ import annotations

import argparse
import json
import logging
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow

from cv_mlops.validate_onnx import run_validation

logger = logging.getLogger(__name__)


def benchmark_directory(
    models_dir: Path = Path("models"),
    report_path: Path = Path("docs/benchmark_report.json"),
    tracking_uri: str | None = None,
    experiment_name: str | None = None,
    imgsz: int = 640,
    runs: int = 10,
) -> dict[str, Any]:
    """Ejecuta benchmark de todos los .onnx en models_dir y los registra en MLflow."""
    onnx_files = sorted(models_dir.glob("*.onnx"))
    if not onnx_files:
        raise FileNotFoundError(
            f"No se encontraron archivos .onnx en {models_dir}. "
            "Ejecuta primero: make export-fp32"
        )

    uri = tracking_uri or os.getenv("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db")
    exp_name = experiment_name or os.getenv("MLFLOW_EXPERIMENT_NAME", "yolo26-webgpu-export")

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(exp_name)

    results: list[dict[str, Any]] = []
    metadata_file = models_dir / "model_metadata.json"

    for onnx_path in onnx_files:
        logger.info("Evaluando artefacto: %s", onnx_path.name)
        report = run_validation(onnx_path=onnx_path, imgsz=imgsz, runs=runs)
        size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 2)
        report["size_mb"] = size_mb
        results.append(report)

        with mlflow.start_run(run_name=onnx_path.stem):
            mlflow.log_params(
                {
                    "model_file": onnx_path.name,
                    "imgsz": imgsz,
                    "runs": runs,
                    "input_type": report["input_type"],
                    "is_nms_free_format": report["is_nms_free_format"],
                }
            )
            mlflow.log_metrics(
                {
                    "size_mb": size_mb,
                    "avg_latency_ms_cpu": report["avg_latency_ms_cpu"],
                    "p95_latency_ms_cpu": report["p95_latency_ms_cpu"],
                    "num_detections": float(report["num_detections"]),
                }
            )
            if metadata_file.is_file():
                mlflow.log_artifact(str(metadata_file), artifact_path="metadata")

    summary = {
        "generated_at_utc": datetime.now(UTC).isoformat(),
        "tracking_uri": uri,
        "experiment_name": exp_name,
        "models": results,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    logger.info("Reporte de benchmark guardado en: %s", report_path)
    return summary


def parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI."""
    parser = argparse.ArgumentParser(description="Benchmark ONNX con tracking en MLflow.")
    parser.add_argument("--models-dir", type=Path, default=Path("models"))
    parser.add_argument("--report", type=Path, default=Path("docs/benchmark_report.json"))
    parser.add_argument("--tracking-uri", type=str, default=None)
    parser.add_argument("--experiment", type=str, default=None)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--runs", type=int, default=10)
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    summary = benchmark_directory(
        models_dir=args.models_dir,
        report_path=args.report,
        tracking_uri=args.tracking_uri,
        experiment_name=args.experiment,
        imgsz=args.imgsz,
        runs=args.runs,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
