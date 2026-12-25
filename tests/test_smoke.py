"""Pruebas básicas de humo para validar la estructura inicial del paquete."""

import cv_mlops


def test_package_imports() -> None:
    """Verifica que el paquete principal se importe correctamente."""
    assert cv_mlops.__version__ == "0.1.0"
