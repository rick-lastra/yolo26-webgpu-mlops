# `yolo26-webgpu-mlops`

> Pipeline MLOps de **Visión Computacional end-to-end**: exportación de **Ultralytics YOLO26** (`nms=False`) a **ONNX**, validación de contrato I/O, benchmarking en **MLflow**, **Quality Gate** determinista y despliegue automático en **GitHub Pages** con inferencia en el navegador vía **ONNX Runtime Web (WebGPU + fallback WASM)**.

[![Live Demo — GitHub Pages](https://img.shields.io/badge/Live%20Demo-GitHub%20Pages-2ea44f?logo=githubpages&logoColor=white)](https://rick-lastra.github.io/yolo26-webgpu-mlops/)
[![CI and deploy to GitHub Pages](https://github.com/rick-lastra/yolo26-webgpu-mlops/actions/workflows/ci-deploy-pages.yml/badge.svg)](https://github.com/rick-lastra/yolo26-webgpu-mlops/actions/workflows/ci-deploy-pages.yml)
![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![ONNX Runtime Web](https://img.shields.io/badge/ONNX%20Runtime-Web-7B61FF?logo=onnx&logoColor=white)
![WebGPU](https://img.shields.io/badge/Acceleration-WebGPU-00599C)
![MLflow](https://img.shields.io/badge/MLflow-Tracking-0194E2?logo=mlflow&logoColor=white)

**Endpoint en vivo:** [https://rick-lastra.github.io/yolo26-webgpu-mlops/](https://rick-lastra.github.io/yolo26-webgpu-mlops/)

---

## 1. Resumen ejecutivo e impacto de negocio

Servir modelos de detección de objetos en tiempo real suele exigir servidores GPU costosos y agrega latencia de red por cada frame enviado al backend. Este repositorio implementa un pipeline reproducible de **Visión Computacional y MLOps** que exporta **YOLO26n** (*end-to-end* sin NMS) a **ONNX FP32**, valida automáticamente su contrato de tensores, registra benchmarks en **MLflow**, ejecuta un **Quality Gate** determinista en CI y despliega una aplicación web estática en **GitHub Pages** donde la inferencia corre 100% en el navegador del usuario con **WebGPU** (y fallback automático a **WASM**), logrando **costo de infraestructura de servidor $0/mes** y privacidad por diseño (las imágenes y el video nunca salen del dispositivo).

### Resumen de resultados clave (`models/model_metadata.json` · `docs/benchmark_report.json`)

| Indicador | Resultado verificado | Criterio / Impacto |
| :--- | :---: | :--- |
| **Artefacto exportado** | `yolo26n_fp32.onnx` (`opset 18`) | Detección *end-to-end* (`nms=False`) |
| **Tamaño del modelo** | **`9.5 MB`** | Apto para descarga rápida en navegador |
| **Latencia CPU (referencia)** | **`78.69 ms`** prom. · **`101.26 ms`** P95 | Benchmark determinista con ONNX Runtime |
| **Quality Gate (CI)** | **`PASSED`** | Tamaño, latencia y contrato I/O validados |
| **Costo de hosting GPU** | **`$0/mes`** | Sitio estático en GitHub Pages (inferencia en cliente) |

---

## 2. Guía rápida (FAQ)

| Pregunta | Respuesta |
| :--- | :--- |
| **¿Dónde pruebo la demo en vivo?** | Abre [https://rick-lastra.github.io/yolo26-webgpu-mlops/](https://rick-lastra.github.io/yolo26-webgpu-mlops/) para probar detección en imagen o webcam directo en tu navegador. |
| **¿Por dónde empiezo en local?** | Clona el repo en WSL Ubuntu, crea el entorno virtual, ejecuta `make install`, `make web-install` y luego `make pipeline`. |
| **¿Dónde se configuran exportación y umbrales del gate?** | En [`configs/export.yaml`](configs/export.yaml) y [`configs/quality_gate.yaml`](configs/quality_gate.yaml). |
| **¿Cómo corro pruebas, linter y Quality Gate?** | Ejecuta `make format`, `make lint`, `make test` y `make quality-gate` (corren en memoria sin descargar pesos ni levantar MLflow). |
| **¿Dónde veo el tracking de benchmarks?** | Ejecuta `make mlflow-ui` y abre `http://127.0.0.1:5000`. |
| **¿Dónde consulto limitaciones y gobernanza?** | En la Model Card ejecutiva: [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md). |

---

## 3. Arquitectura del sistema

```mermaid
flowchart TD
    A["YOLO26n (.pt · Ultralytics)"] -->|"export.py · configs/export.yaml"| B["ONNX FP32<br/>nms=False · opset 18"]
    B --> C["models/model_metadata.json"]
    B -->|"validate_onnx.py"| D["Validación I/O<br/>[1, 3, 640, 640] → [1, 1000, 6]<br/>+ benchmark CPU"]
    D -->|"benchmark_mlflow.py"| E["MLflow Tracking<br/>sqlite:///mlflow.db"]
    E --> F["docs/benchmark_report.json"]
    F -->|"quality_gate.py · configs/quality_gate.yaml"| G["Quality Gate<br/>tamaño · latencia · NMS-free"]
    G -->|"GitHub Actions · ci-deploy-pages.yml"| H["Exportación ONNX en CI<br/>Build web · Vite · TypeScript"]
    H --> I["GitHub Pages<br/>inferencia en cliente: WebGPU / fallback WASM"]
```

---

## 4. Stack tecnológico y estructura del repositorio

### Stack tecnológico

| Capa | Tecnologías | Propósito |
| :--- | :--- | :--- |
| **Visión computacional y exportación** | Python 3.11+, Ultralytics YOLO26, ONNX (`opset 18`), ONNX Runtime | Exportación *end-to-end* sin NMS, validación de tensores y benchmark CPU |
| **MLOps, tracking y calidad** | MLflow (`sqlite:///mlflow.db`), `pytest`, `ruff`, Quality Gate YAML | Registro de benchmarks, pruebas unitarias en memoria y compuerta automatizada |
| **Frontend e inferencia cliente** | TypeScript, Vite, ONNX Runtime Web (`WebGPU` + fallback `WASM`) | Detección en tiempo real en imagen y webcam directo en el navegador |
| **Automatización y CI/CD** | GitHub Actions, GitHub Pages, Makefile, Bash (`run_pipeline.sh`) | Pipeline reproducible, exportación ONNX en CI y despliegue estático automático |

### Estructura del repositorio

```text
yolo26-webgpu-mlops/
├── .github/workflows/
│   └── ci-deploy-pages.yml         # CI (ruff, pytest, quality gate) + export ONNX + deploy Pages
├── configs/
│   ├── export.yaml                 # Parámetros de exportación YOLO26 → ONNX
│   └── quality_gate.yaml           # Umbrales deterministas de tamaño, latencia y contrato
├── docs/
│   ├── MODEL_CARD.md               # Model Card ejecutiva (uso, métricas, privacidad y límites)
│   ├── benchmark_report.json       # Reporte versionado consumido por el Quality Gate
│   └── capturas/                   # Evidencias visuales de exportación, MLflow, CI y demo live
├── models/
│   └── model_metadata.json         # Contrato I/O y metadata versionada del artefacto ONNX
├── scripts/
│   └── run_pipeline.sh             # Orquestador end-to-end en Linux
├── src/cv_mlops/
│   ├── export.py                   # Exportación reproducible YOLO26 (.pt → .onnx) + metadata
│   ├── validate_onnx.py            # Validación de shapes/dtypes y benchmark de latencia CPU
│   ├── benchmark_mlflow.py         # Tracking de métricas y artefactos en MLflow
│   └── quality_gate.py             # Evaluación automatizada contra configs/quality_gate.yaml
├── tests/
│   ├── test_smoke.py               # Verificación base de entorno y paquete
│   ├── test_export.py              # Pruebas de contrato I/O y exportación (en memoria)
│   └── test_quality_gate.py        # Pruebas de aprobación y rechazo del Quality Gate
├── web/
│   ├── index.html
│   ├── package.json
│   ├── vite.config.ts
│   ├── public/coi-serviceworker.js
│   └── src/
│       ├── main.ts                 # UI de imagen/webcam, controles y renderizado de cajas
│       ├── yolo.ts                 # Pre/posprocesamiento y sesión ONNX Runtime Web
│       ├── cocoLabels.ts           # Etiquetas COCO (80 clases)
│       └── styles.css
├── .env.example
├── .gitignore
├── Makefile
└── pyproject.toml
```

*(Los pesos binarios `*.pt` y `*.onnx`, `mlflow.db`, `mlruns/`, `mlartifacts/`, `web/node_modules/` y `web/dist/` quedan excluidos de Git.)*

---

## 5. Decisiones de ingeniería y trade-offs

- **Inferencia en el cliente (`WebGPU` + fallback `WASM`):** elimina costos de servidores GPU y latencia de red por frame; el despliegue final es un sitio estático en **GitHub Pages** y los datos del usuario nunca salen del navegador.
- **Cabeza *end-to-end* sin NMS (`nms=False`):** simplifica drásticamente el posprocesamiento en TypeScript al recibir `output0` con shape `[1, 1000, 6]` (`[x1, y1, x2, y2, confidence, class_id]`).
- **Compatibilidad del runtime WASM en GitHub Pages:** el frontend alinea la versión de los assets WASM de `onnxruntime-web` con la dependencia instalada y deshabilita workers pthread incompatibles cuando el host no inyecta cabeceras `COOP/COEP`, garantizando fallback estable en cualquier navegador.
- **Quality Gate determinista en CI:** el job `quality-and-gate` evalúa el reporte versionado `docs/benchmark_report.json` contra `configs/quality_gate.yaml`, evitando falsos negativos por variabilidad de CPU en los runners de GitHub Actions.
- **Descarga y exportación de pesos en CI sin contaminar Git:** los binarios pesados (`*.pt`, `*.onnx`) se ignoran en el repositorio; el job `build-and-deploy` descarga `yolo26n.pt` desde Ultralytics y exporta `yolo26n_fp32.onnx` antes de compilar `web/dist/`.
- **Pruebas rápidas en memoria:** la suite `pytest` valida contratos y reglas del Quality Gate sin depender de pesos descargados ni de un servidor MLflow activo.

---

## 6. Evaluación, resultados y comparativa

Valores verificados en [`models/model_metadata.json`](models/model_metadata.json) y [`docs/benchmark_report.json`](docs/benchmark_report.json):

| Artefacto | Precisión | Input | Output | NMS-free | Tamaño (MB) | Latencia prom. CPU (ms) | Latencia P95 CPU (ms) | Quality Gate |
| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |
| `yolo26n_fp32.onnx` | `fp32` | `[1, 3, 640, 640]` | `[1, 1000, 6]` | `true` | `9.5` | `78.69` | `101.26` | **`PASSED`** |

### Lectura honesta de resultados y limitaciones
- **Referencia CPU vs. navegador:** las latencias registradas en la tabla corresponden al benchmark reproducible en CPU con ONNX Runtime; los FPS reales en navegador dependen del soporte **WebGPU** y la GPU local del usuario (con menor velocidad en modo fallback **WASM**).
- **Alcance de validación:** actualmente el Quality Gate valida contrato I/O, tamaño del modelo, bandera `nms=False` y latencia CPU; la evaluación cuantitativa de `mAP` sobre un subconjunto curado de validación y la comparativa contra variantes cuantizadas (`fp16` / `int8`) quedan documentadas como siguientes pasos.

---

## 7. Evidencia de ejecución y observabilidad (`docs/capturas/`)

### Pipeline, exportación ONNX y Quality Gate (`pytest`)
![Exportación ONNX FP32](docs/capturas/01_export_validate_a.png)
![Validación del modelo ONNX](docs/capturas/01_export_validate_b.png)
![Quality Gate y pytest](docs/capturas/03_quality_gate_pytest.png)

### Tracking de benchmarks en MLflow UI
![MLflow UI](docs/capturas/02_mlflow_ui.png)

### Interfaz de consumo en acción (WebGPU en local y en GitHub Pages)
![Demo WebGPU en imagen (local)](docs/capturas/04_webgpu_demo_imagen.png)
![Demo WebGPU en webcam (local)](docs/capturas/04_webgpu_demo_webcam.png)
![Endpoint de GitHub Pages detectando objetos en una imagen](docs/capturas/06_webgpu_demo_imagen.png)
![Endpoint de GitHub Pages detectando objetos con la webcam](docs/capturas/06_webgpu_demo_webcam.png)

### CI/CD en GitHub Actions y despliegue a GitHub Pages
![GitHub Actions desplegando a GitHub Pages](docs/capturas/05_github_actions_pages.png)

---

## 8. Requisitos previos y cómo reproducir paso a paso

### Requisitos previos
- **Sistema operativo:** Linux o WSL Ubuntu (repositorio en el sistema de archivos nativo de Linux, no en `/mnt/c/`).
- **Python:** `3.11+` (`3.12` probado en WSL).
- **Node.js:** Node LTS instalado de forma nativa en WSL mediante `nvm` y librería `libatomic1` (`sudo apt install -y libatomic1`), evitando invocar el Node de Windows (`/mnt/c/...`).
- **Herramientas:** `make`, `git` y navegador moderno con soporte WebGPU (Chrome/Edge) o WASM.

### Reproducción paso a paso

```bash
# 1. Clonar el repositorio y configurar el entorno Python en WSL Ubuntu
git clone https://github.com/rick-lastra/yolo26-webgpu-mlops.git
cd yolo26-webgpu-mlops
cp .env.example .env
python3.12 -m venv .venv
source .venv/bin/activate
make install

# 2. Instalar dependencias del frontend (requiere Node.js LTS nativo en WSL)
make web-install

# 3. Ejecutar el pipeline completo (export → validate → benchmark → quality gate → copy → build)
make pipeline

# 4. Verificar calidad de código, pruebas, Quality Gate y build web
make format
make lint
make test
make quality-gate
make web-build

# 5. (Opcional) Inspeccionar las corridas en MLflow UI (http://127.0.0.1:5000)
make mlflow-ui

# 6. Levantar la app web en local
make web-dev
```

---

## 9. Interfaz de uso y contrato de entrada/salida

Dado que la inferencia corre en el navegador (`web/src/yolo.ts`), la verificación técnica por CLI valida el contrato de tensores y los umbrales del modelo antes del despliegue:

```bash
# Validar contrato I/O y medir latencia en CPU
make validate-onnx

# Ejecutar el Quality Gate sobre docs/benchmark_report.json
make quality-gate
```

### Contrato de tensores esperado por el frontend

| Tensor | Nombre | Tipo (`dtype`) | Shape | Semántica |
| :--- | :---: | :---: | :---: | :--- |
| **Input** | `images` | `tensor(float)` | `[1, 3, 640, 640]` | Imagen RGB redimensionada/normalizada en `[0, 1]`, layout `NCHW` |
| **Output** | `output0` | `tensor(float)` | `[1, 1000, 6]` | Detecciones *NMS-free*: `[x1, y1, x2, y2, confidence, class_id]` |

---

## 10. Despliegue, CI/CD, monitoreo y gobernanza

- **CI/CD automático (GitHub Actions → GitHub Pages):** [`.github/workflows/ci-deploy-pages.yml`](.github/workflows/ci-deploy-pages.yml) ejecuta dos jobs:
  1. `quality-and-gate` (en cada `push` y `pull_request` a `main`): `ruff check`, `ruff format --check`, `pytest -v` y `python -m cv_mlops.quality_gate`.
  2. `build-and-deploy` (en `push` a `main`): descarga `yolo26n.pt`, exporta `yolo26n_fp32.onnx`, lo copia a `web/public/models/`, compila `web/` (`npm ci && npm run build`) y publica `web/dist/` en **GitHub Pages**.
- **Configuración única en GitHub:** **Settings → Pages → Build and deployment → Source → `GitHub Actions`**.
- **URL pública:** [https://rick-lastra.github.io/yolo26-webgpu-mlops/](https://rick-lastra.github.io/yolo26-webgpu-mlops/)
- **Gobernanza y Model Card:** consulta [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) para uso previsto, contrato I/O, métricas reales, limitaciones, privacidad por diseño y plan de mantenimiento.
- **Siguientes pasos de evolución:**
  1. Incorporar variantes cuantizadas (`fp16` / `int8`) con selector de precisión en la interfaz web y tabla comparativa de tamaño vs. latencia.
  2. Registrar telemetría opcional en cliente de FPS reales comparando **WebGPU** vs. **WASM**.
  3. Integrar evaluación automatizada de `mAP` sobre un dataset de validación curado dentro del Quality Gate.

---

## 11. Autor y créditos

- **Autor:** Ricardo Alejandro Lastra Dueñas
- **Caso de Uso:** Detección de objetos en imágenes y video en tiempo real desde el navegador usando YOLO26 + ONNX Runtime Web (WebGPU/WASM) con flujo MLOps end-to-end
- **Fecha:** Diciembre 2026
