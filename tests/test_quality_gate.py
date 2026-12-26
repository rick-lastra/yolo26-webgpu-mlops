"""Pruebas unitarias para el quality gate del artefacto ONNX."""

from cv_mlops.quality_gate import evaluate_model_report


def test_quality_gate_passes_valid_model() -> None:
    report = {
        "model": "yolo26n_fp32.onnx",
        "size_mb": 9.9,
        "avg_latency_ms_cpu": 45.2,
        "is_nms_free_format": True,
    }
    thresholds = {
        "max_size_mb": 15.0,
        "max_avg_latency_ms_cpu": 250.0,
        "require_nms_free": True,
    }
    passed, failures = evaluate_model_report(report, thresholds)
    assert passed is True
    assert failures == []


def test_quality_gate_fails_on_size_latency_and_format() -> None:
    report = {
        "model": "heavy_model.onnx",
        "size_mb": 25.0,
        "avg_latency_ms_cpu": 400.0,
        "is_nms_free_format": False,
    }
    thresholds = {
        "max_size_mb": 15.0,
        "max_avg_latency_ms_cpu": 250.0,
        "require_nms_free": True,
    }
    passed, failures = evaluate_model_report(report, thresholds)
    assert passed is False
    assert len(failures) == 3
