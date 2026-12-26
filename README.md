# `yolo26-webgpu-mlops`

[![Live Demo — GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2ea44f?logo=githubpages&logoColor=white)](https://rick-lastra.github.io/yolo26-webgpu-mlops/)

**Endpoint en vivo:** [https://rick-lastra.github.io/yolo26-webgpu-mlops/](https://rick-lastra.github.io/yolo26-webgpu-mlops/)

[![CI and deploy to GitHub Pages](https://github.com/rick-lastra/yolo26-webgpu-mlops/actions/workflows/ci-deploy-pages.yml/badge.svg)](https://github.com/rick-lastra/yolo26-webgpu-mlops/actions/workflows/ci-deploy-pages.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-7B61FF?logo=onnx&logoColor=white)
![WebGPU](https://img.shields.io/badge/Acceleration-WebGPU-00599C)

## 1. Resumen y objetivo de negocio

Pipeline end-to-end de **Visión Computacional y MLOps** que exporta **Ultralytics YOLO26** (`nms=False`, detección *end-to-end*) a **ONNX**, valida su contrato de entrada/salida, registra benchmarks en **MLflow**, aplica un **Quality Gate** automatizado y despliega una aplicación web estática en **GitHub Pages** con inferencia **en el navegador** vía **ONNX Runtime Web + WebGPU** (con fallback automático a **WebAssembly / WASM**). El proyecto demuestra competencias clave de ingeniería ML/MLOps —reproducibilidad, control de calidad, tracking de experimentos, gobernanza y entrega sin costo de servidores GPU— listas para entornos reales de producción.

---

## 2. Arquitectura del sistema

```mermaid
flowchart TD
    A["YOLO26n (.pt · Ultralytics)"] -->|"export.py · configs/export.yaml"| B["ONNX FP32<br/>nms=False · opset 18"]
    B --> C["models/model_metadata.json"]
    B -->|"validate_onnx.py"| D["Validación I/O<br/>[1, 3, 640, 640] → [1, 1000, 6]<br/>+ benchmark CPU"]
    D -->|"benchmark_mlflow.py"| E["MLflow Tracking<br/>sqlite:///mlflow.db"]
    E --> F["docs/benchmark_report.json"]
    F -->|"quality_gate.py · configs/quality_gate.yaml"| G["Quality Gate<br/>tamaño · latencia · NMS-free"]
    G -->|"GitHub Actions · ci-deploy-pages.yml"| H["Exportación ONNX en CI<br/>Build web · Vite · TypeScript · coi-serviceworker"]
    H --> I["GitHub Pages<br/>inferencia en cliente: WebGPU / fallback WASM"]
```

---

## 3. Decisiones de ingeniería

- **Inferencia en el cliente (WebGPU + WASM):** elimina costos de servidores GPU y latencia de red por frame; el despliegue final es un sitio estático en **GitHub Pages**.
- **Cabeza *end-to-end* sin NMS (`nms=False`):** simplifica el posprocesamiento en TypeScript al recibir `output0` con shape `[1, 1000, 6]` (`[x1, y1, x2, y2, confidence, class_id]`).
- **Compatibilidad `COOP/COEP` en GitHub Pages:** se incluye `web/public/coi-serviceworker.js` para habilitar *multithreading* (`SharedArrayBuffer`) cuando el navegador utiliza el fallback **WASM**.
- **Quality Gate determinístico en CI:** el job `quality-and-gate` evalúa el reporte versionado `docs/benchmark_report.json` contra `configs/quality_gate.yaml`, evitando falsos negativos por variabilidad de CPU en los runners de GitHub Actions.
- **Descarga automática de pesos oficiales en deploy:** los binarios pesados (`*.pt`, `*.onnx`) se ignoran en Git; el job `build-and-deploy` descarga `yolo26n.pt` desde Ultralytics para exportar `yolo26n_fp32.onnx` antes de compilar `web/dist/`.
- **Higiene del repositorio y pruebas rápidas:** `mlflow.db`, `mlruns/`, `mlartifacts/`, `web/node_modules/` y `web/dist/` quedan fuera de Git; solo se versionan `models/model_metadata.json`, `docs/benchmark_report.json`, `docs/MODEL_CARD.md` y las capturas en `docs/capturas/`. La suite en `pytest` corre en memoria sin depender de pesos ni de MLflow activo.

---

## 4. Resultados y comparativa de modelos

Valores de `models/model_metadata.json` y `docs/benchmark_report.json`:

| Artefacto | Precisión | Input | Output | NMS-free | Tamaño (MB) | Latencia prom. CPU (ms) | Latencia P95 CPU (ms) | Quality Gate |
| --- | --- | --- | --- | :---: | ---: | ---: | ---: | :---: |
| `yolo26n_fp32.onnx` | `fp32` | `[1, 3, 640, 640]` | `[1, 1000, 6]` | `true` | `9.5` | `78.69` | `101.26` | `PASSED` |

> **Nota sobre rendimiento:** los tiempos de la tabla corresponden al benchmark de referencia en CPU con ONNX Runtime; la latencia y los FPS reales en navegador dependen del soporte **WebGPU** y la GPU local del usuario.

---

## 5. Evidencia de ejecución (`docs/capturas/`)


1. **Exportación y validación ONNX (`make export-fp32` / `make validate-onnx`):**
      ![Exportación ONNX FP32](docs/capturas/01_export_validate_a.png)
      ![Validación del modelo ONNX](docs/capturas/01_export_validate_b.png)

2. **MLflow UI (tracking del benchmark):**
      ![MLflow UI](docs/capturas/02_mlflow_ui.png)

3. **Quality Gate aprobado y suite de pruebas:**
      ![Quality Gate y pytest](docs/capturas/03_quality_gate_pytest.png)

4. **Demo WebGPU con detección en imagen:**
      ![Demo WebGPU en imagen](docs/capturas/04_webgpu_demo_imagen.png)

5. **Demo WebGPU con detección en webcam:**
      ![Demo WebGPU en webcam](docs/capturas/04_webgpu_demo_webcam.png)

6. **Workflow de GitHub Actions desplegando a GitHub Pages:**
      ![GitHub Actions desplegando a GitHub Pages](docs/capturas/05_github_actions_pages.png)

7. **Endpoint de GitHub Pages: detección en imagen**
      ![Endpoint de GitHub Pages detectando objetos en una imagen](docs/capturas/06_webgpu_demo_imagen.png)

8. **Endpoint de GitHub Pages: detección con webcam**
      ![Endpoint de GitHub Pages detectando objetos con la webcam](docs/capturas/06_webgpu_demo_webcam.png)

</details>

---

## 6. Cómo reproducir paso a paso

```bash
# 1. Clonar el repositorio y configurar el entorno Python en WSL Ubuntu
git clone [https://github.com/rick-lastra/yolo26-webgpu-mlops.git](https://github.com/rick-lastra/yolo26-webgpu-mlops.git)
cd yolo26-webgpu-mlops
cp .env.example .env
python3.12 -m venv .venv
source .venv/bin/activate
make install

# 2. Instalar dependencias del frontend (requiere Node.js LTS nativo en WSL)
make web-install

# 3. Ejecutar el pipeline completo (export → validate → benchmark → quality gate → copy → build)
make pipeline

# 4. Verificar calidad de código, pruebas y build
make format
make lint
make test
make quality-gate
make web-build

# 5. (Opcional) Inspeccionar las corridas en MLflow UI
make mlflow-ui

# 6. Levantar la app web en local
make web-dev
```

> **Tip en WSL:** si `make` o `npm` invoca Node de Windows (`/mnt/c/...`), instala Node LTS nativo en WSL con `nvm` y `libatomic1` (`sudo apt install -y libatomic1`), y antepón el directorio `bin` de `nvm` al `PATH` en el `Makefile`.

---

## 7. Ejemplos de uso y contrato de inferencia

Al ejecutarse la inferencia en el navegador (`web/src/yolo.ts`), la verificación por línea de comandos valida el contrato I/O y los umbrales del modelo:

```bash
# Validar contrato I/O y medir latencia en CPU
make validate-onnx

# Ejecutar el Quality Gate sobre docs/benchmark_report.json
make quality-gate
```

**Contrato de entrada y salida esperado por el frontend:**

- **Input (`images`):** `tensor(float)` con shape `[1, 3, 640, 640]` (RGB normalizado a `[0, 1]`, layout NCHW).
- **Output (`output0`):** `tensor(float)` con shape `[1, 1000, 6]` donde cada fila representa `[x1, y1, x2, y2, confidence, class_id]`.

---

## 8. Despliegue Cloud, CI/CD, Monitoreo y Model Card

- **CI/CD automático (GitHub Actions → GitHub Pages):** `.github/workflows/ci-deploy-pages.yml` ejecuta:
  1. `quality-and-gate` (en cada `push` y `pull_request` a `main`): `ruff check`, `ruff format --check`, `pytest -v` y `cv_mlops.quality_gate`.
  2. `build-and-deploy` (en `push` a `main`): descarga `yolo26n.pt`, exporta `yolo26n_fp32.onnx`, lo copia a `web/public/models/`, compila `web/` (`npm ci && npm run build`) y publica `web/dist/` en **GitHub Pages**.
- **Configuración única en GitHub:** **Settings → Pages → Build and deployment → Source → `GitHub Actions`**.
- **URL pública:** `https://rick-lastra.github.io/yolo26-webgpu-mlops/`
- **Model Card ejecutiva:** consulta [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) para uso previsto, contrato I/O, métricas reales, limitaciones, privacidad por diseño y plan de mantenimiento.
- **Siguientes pasos de monitoreo y evolución:** añadir exportaciones cuantizadas (`fp16` / `int8`) con selector de precisión en la UI, registrar comparativas de FPS reales entre **WebGPU** y **WASM**, e incorporar evaluación de `mAP` sobre un dataset de validación curado.

---

## Autor

- **Autor:** Ricardo Alejandro Lastra Dueñas
- **Caso de Uso:**  Demostración de detección de objetos en imágenes y video en tiempo real desde el navegador, usando YOLO26 con WebGPU demostrando un flujo MLOps end-to-end.
- **Fecha:** Diciembre 2026