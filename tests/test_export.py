"""Pruebas unitarias para utilidades de exportación y validación ONNX."""

import numpy as np
import pytest

from cv_mlops.export import _parse_ort_metadata, build_metadata_payload
from cv_mlops.validate_onnx import (
    extract_top_detections,
    preprocess_image,
    validate_output_shape,
)


def test_parse_ort_metadata_converts_literals() -> None:
    raw = {
        "names": "{0: 'person', 1: 'bicycle'}",
        "task": "detect",
        "imgsz": "[640, 640]",
        "end2end": "True",
    }
    parsed = _parse_ort_metadata(raw)
    assert parsed["names"] == {0: "person", 1: "bicycle"}
    assert parsed["imgsz"] == [640, 640]
    assert parsed["end2end"] is True
    assert parsed["task"] == "detect"


def test_build_metadata_payload_counts_classes() -> None:
    config = {
        "model": {
            "weights": "yolo26n.pt",
            "imgsz": 640,
            "nms": False,
            "dynamic": False,
            "opset": 18,
        }
    }
    onnx_info = {
        "file_name": "yolo26n_fp32.onnx",
        "size_mb": 9.9,
        "inputs": [{"name": "images", "shape": [1, 3, 640, 640], "type": "tensor(float)"}],
        "outputs": [{"name": "output0", "shape": [1, 1000, 6], "type": "tensor(float)"}],
        "onnx_metadata": {"task": "detect", "end2end": True, "names": {0: "person", 1: "car"}},
    }
    payload = build_metadata_payload(config=config, precision="fp32", onnx_info=onnx_info)
    assert payload["num_classes"] == 2
    assert payload["file_name"] == "yolo26n_fp32.onnx"
    assert payload["nms_arg"] is False


def test_preprocess_image_returns_nchw_normalized() -> None:
    tensor = preprocess_image(image_path=None, imgsz=320, dtype="tensor(float)")
    assert tensor.shape == (1, 3, 320, 320)
    assert tensor.dtype == np.float32
    assert 0.0 <= float(tensor.min()) <= float(tensor.max()) <= 1.0


def test_validate_output_shape_nms_free() -> None:
    assert validate_output_shape((1, 1000, 6), nms_free=True) is True
    assert validate_output_shape((1, 84, 8400), nms_free=True) is False


def test_extract_top_detections_filters_and_sorts() -> None:
    raw = np.array(
        [
            [
                [10, 20, 100, 200, 0.15, 0],
                [15, 25, 110, 210, 0.85, 2],
                [5, 5, 50, 50, 0.60, 0],
            ]
        ],
        dtype=np.float32,
    )
    dets = extract_top_detections(raw, conf_threshold=0.25)
    assert len(dets) == 2
    assert dets[0]["class_id"] == 2
    assert dets[0]["confidence"] == pytest.approx(0.85)
