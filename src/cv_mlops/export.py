"""Exportación reproducible de YOLO26 a ONNX y generación de metadata."""

from __future__ import annotations

import argparse
import ast
import json
import logging
import shutil
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import onnxruntime as ort
import yaml
from ultralytics import YOLO

logger = logging.getLogger(__name__)


def load_export_config(config_path: Path = Path("configs/export.yaml")) -> dict[str, Any]:
    """Carga la configuración YAML de exportación."""
    with config_path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Configuración inválida en {config_path}")
    return data


def _parse_ort_metadata(raw_meta: dict[str, str]) -> dict[str, Any]:
    """Convierte valores serializados en la metadata de ONNX a tipos Python."""
    parsed: dict[str, Any] = {}
    for key in ("names", "task", "imgsz", "stride", "batch", "end2end"):
        if key not in raw_meta:
            continue
        value = raw_meta[key]
        if key in {"names", "imgsz", "stride", "batch", "end2end"}:
            try:
                parsed[key] = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                parsed[key] = value
        else:
            parsed[key] = value
    return parsed


def inspect_onnx_model(onnx_path: Path) -> dict[str, Any]:
    """Inspecciona shapes, tipos y metadata de un archivo ONNX usando ONNX Runtime."""
    if not onnx_path.is_file():
        raise FileNotFoundError(f"No existe el archivo ONNX: {onnx_path}")

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs = [
        {"name": inp.name, "shape": list(inp.shape), "type": inp.type}
        for inp in session.get_inputs()
    ]
    outputs = [
        {"name": out.name, "shape": list(out.shape), "type": out.type}
        for out in session.get_outputs()
    ]
    raw_meta = session.get_modelmeta().custom_metadata_map
    parsed_meta = _parse_ort_metadata(raw_meta)

    return {
        "file_name": onnx_path.name,
        "size_mb": round(onnx_path.stat().st_size / (1024 * 1024), 2),
        "inputs": inputs,
        "outputs": outputs,
        "onnx_metadata": parsed_meta,
    }


def build_metadata_payload(
    config: dict[str, Any],
    precision: str,
    onnx_info: dict[str, Any],
) -> dict[str, Any]:
    """Construye el diccionario serializable para models/model_metadata.json."""
    model_cfg = config["model"]
    names = onnx_info.get("onnx_metadata", {}).get("names", {})
    class_count = len(names) if isinstance(names, (dict | list)) else 0

    return {
        "model_weights": model_cfg["weights"],
        "precision": precision,
        "exported_at_utc": datetime.now(UTC).isoformat(),
        "imgsz": int(model_cfg["imgsz"]),
        "nms_arg": model_cfg["nms"],
        "dynamic": bool(model_cfg["dynamic"]),
        "opset": int(model_cfg["opset"]),
        "file_name": onnx_info["file_name"],
        "size_mb": onnx_info["size_mb"],
        "inputs": onnx_info["inputs"],
        "outputs": onnx_info["outputs"],
        "task": onnx_info.get("onnx_metadata", {}).get("task"),
        "end2end": onnx_info.get("onnx_metadata", {}).get("end2end"),
        "num_classes": class_count,
    }


def export_yolo26_to_onnx(
    config_path: Path = Path("configs/export.yaml"),
    precision: str = "fp32",
    data_yaml: str | None = None,
) -> Path:
    """Exporta el modelo YOLO26 a ONNX y guarda su metadata en JSON."""
    if precision not in {"fp32", "fp16", "int8"}:
        raise ValueError(f"Precisión no soportada: {precision}. Usa fp32, fp16 o int8.")

    config = load_export_config(config_path)
    model_cfg = config["model"]
    out_cfg = config["outputs"]

    models_dir = Path(out_cfg["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = Path(out_cfg["metadata_path"])
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    logger.info("Cargando pesos base: %s", model_cfg["weights"])
    model = YOLO(model_cfg["weights"])

    export_kwargs: dict[str, Any] = {
        "format": "onnx",
        "imgsz": int(model_cfg["imgsz"]),
        "dynamic": bool(model_cfg["dynamic"]),
        "simplify": bool(model_cfg["simplify"]),
        "nms": model_cfg["nms"],
        "opset": int(model_cfg["opset"]),
    }

    if precision == "fp16":
        export_kwargs["quantize"] = 16
    elif precision == "int8":
        export_kwargs["quantize"] = 8
        export_kwargs["data"] = data_yaml or "coco8.yaml"

    logger.info("Exportando a ONNX (precision=%s) con args=%s", precision, export_kwargs)
    exported_str = model.export(**export_kwargs)
    exported_path = Path(exported_str)

    stem = Path(model_cfg["weights"]).stem
    target_path = models_dir / f"{stem}_{precision}.onnx"
    shutil.move(str(exported_path), str(target_path))
    logger.info("Artefacto guardado en: %s", target_path)

    onnx_info = inspect_onnx_model(target_path)
    metadata = build_metadata_payload(config=config, precision=precision, onnx_info=onnx_info)
    metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info("Metadata escrita en: %s", metadata_path)

    return target_path


def parse_args() -> argparse.Namespace:
    """Parsea argumentos CLI."""
    parser = argparse.ArgumentParser(description="Exporta YOLO26 a ONNX.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/export.yaml"),
        help="Ruta al YAML de configuración.",
    )
    parser.add_argument(
        "--precision",
        choices=["fp32", "fp16", "int8"],
        default="fp32",
        help="Precisión de exportación.",
    )
    parser.add_argument(
        "--data",
        type=str,
        default=None,
        help="Dataset YAML para calibración en INT8 (por defecto coco8.yaml).",
    )
    return parser.parse_args()


def main() -> None:
    """Punto de entrada CLI."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    args = parse_args()
    export_yolo26_to_onnx(
        config_path=args.config,
        precision=args.precision,
        data_yaml=args.data,
    )


if __name__ == "__main__":
    main()
