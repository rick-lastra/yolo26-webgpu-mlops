"""Quality gate automatizado para validar artefactos YOLO26 ONNX antes de web."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any

import yaml

logger = logging.getLogger(__name__)


def load_thresholds(config_path: Path = Path("configs/quality_gate.yaml")) -> dict[str, Any]:
    """Carga los umbrales del quality gate desde YAML."""
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict) or "thresholds" not in data:
        raise ValueError(f"Formato inválido en {config_path}: falta 'thresholds'.")
    return dict(data["thresholds"])


def evaluate_model_report(
    report: dict[str, Any],
    thresholds: dict[str, Any],
) -> tuple[bool, list[str]]:
    """Valida un diccionario de benchmark contra los umbrales configurados."""
    failures: list[str] = []

    max_size = float(thresholds.get("max_size_mb", 15.0))
    size_mb = float(report.get("size_mb", 0.0))
    if size_mb > max_size:
        failures.append(f"size_mb={size_mb:.2f} excede max_size_mb={max_size:.2f}")

    max_latency = float(thresholds.get("max_avg_latency_ms_cpu", 250.0))
    avg_latency = float(report.get("avg_latency_ms_cpu", 0.0))
    if avg_latency > max_latency:
        failures.append(
            f"avg_latency_ms_cpu={avg_latency:.2f} excede max_avg_latency_ms_cpu={max_latency:.2f}"
        )

    require_nms_free = bool(thresholds.get("require_nms_free", True))
    is_nms_free = bool(report.get("is_nms_free_format", False))
    if require_nms_free and not is_nms_free:
        failures.append("El modelo no cumple el formato NMS-free esperado (1, N, 6).")

    return len(failures) == 0, failures


def parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI."""
    parser = argparse.ArgumentParser(description="Ejecuta el quality gate sobre el benchmark.")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("docs/benchmark_report.json"),
        help="Ruta al archivo JSON de benchmark.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/quality_gate.yaml"),
        help="Ruta al archivo YAML de umbrales.",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    if not args.report.is_file():
        raise FileNotFoundError(
            f"No existe el reporte {args.report}. Ejecuta primero: make benchmark"
        )

    payload = json.loads(args.report.read_text(encoding="utf-8"))
    models = payload.get("models", [])
    if not models:
        logger.error("El reporte %s no contiene modelos evaluados.", args.report)
        sys.exit(1)

    thresholds = load_thresholds(args.config)
    all_passed = True
    for entry in models:
        passed, failures = evaluate_model_report(entry, thresholds)
        name = entry.get("model", "unknown")
        if passed:
            logger.info("QUALITY GATE PASSED: %s", name)
        else:
            all_passed = False
            logger.error("QUALITY GATE FAILED: %s -> %s", name, "; ".join(failures))

    if not all_passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
