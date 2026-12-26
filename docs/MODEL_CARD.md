# Model Card — YOLO26n FP32 ONNX

## Resumen ejecutivo

| Campo | Valor documentado |
|---|---|
| Artefacto | `yolo26n_fp32.onnx` |
| Pesos de origen | `yolo26n.pt` |
| Tarea | Detección de objetos, 80 clases |
| Formato / precisión | ONNX, FP32 |
| Entrada | `images`: `[1, 3, 640, 640]`, `tensor(float)` |
| Salida | `output0`: `[1, 1000, 6]`, `tensor(float)` |
| Tamaño registrado | 9.48 MB |
| Exportación registrada | ONNX opset 18, dimensiones estáticas, `nms=false`, end-to-end |
| Runtime del demo | ONNX Runtime Web; intenta WebGPU y usa WASM como fallback |

Esta tarjeta describe el artefacto y la aplicación contenidos en este repositorio. Las métricas de latencia disponibles son de ejecución CPU y no deben interpretarse como mediciones de WebGPU ni como métricas de calidad predictiva.

## Uso previsto

El uso previsto es una demostración técnica y exploratoria de detección de objetos en imágenes seleccionadas por una persona o en frames de webcam, ejecutada en el navegador. El demo muestra las detecciones y permite ajustar el umbral de confianza.

No está validado ni destinado para decisiones médicas, legales, de seguridad, vigilancia, empleo, crédito u otros usos de alto impacto. No debe ser el único fundamento de decisiones que afecten a personas, bienes o seguridad.

## Alcance y contrato de inferencia

El modelo recibe un tensor `float32` de forma `[1, 3, 640, 640]`, con canales RGB en orden NCHW. El cliente convierte los valores de los píxeles a `[0, 1]` dividiendo cada canal por 255.

La aplicación dibuja la imagen o el frame en un canvas cuadrado de 640 × 640; por tanto, imágenes no cuadradas se deforman en lugar de conservar proporción mediante letterboxing. La entrada tiene batch fijo de 1 y dimensiones estáticas.

La salida es un tensor `[1, 1000, 6]`. Cada fila se interpreta como:

`[x1, y1, x2, y2, confidence, class_id]`

El cliente descarta filas por debajo del umbral configurado y ordena las restantes por confianza. El umbral inicial del demo es 0.35 y la interfaz permite ajustarlo de 0.10 a 0.90. La validación Python del benchmark usa un umbral distinto (0.25); por ello, sus recuentos de detecciones no son directamente comparables con los del demo.

El export se configura con `nms=false` y el reporte marca el formato como NMS-free. El demo intenta usar WebGPU cuando está disponible y puede inicializarlo; si no, recurre a WASM. La compatibilidad y el rendimiento dependen del navegador, dispositivo y backend.

## Métricas registradas

El benchmark versionado fue generado el 26 de diciembre de 2026. Reporta:

| Métrica | Valor |
|---|---:|
| Tamaño ONNX | 9.48 MB |
| Latencia media de inferencia CPU | 45.98 ms |
| Latencia p95 de inferencia CPU | 62.41 ms |
| Formato NMS-free | Sí |
| Forma de entrada | `[1, 3, 640, 640]` |
| Forma de salida | `[1, 1000, 6]` |

El Quality Gate configurado exige tamaño máximo de 15.0 MB, latencia CPU media máxima de 250.0 ms y formato NMS-free; los valores del reporte satisfacen esos controles. Estos son controles de tamaño, latencia y formato del artefacto, no umbrales de exactitud.

El reporte también registra una detección (`class_id=16`, confianza 0.3627). La validación que produce el reporte, al ejecutarse sin imagen, usa ruido aleatorio determinista con semilla 42. Por ello, esa detección es un resultado de una entrada sintética y **no** evidencia de desempeño sobre imágenes reales.

No se dispone en los artefactos de este repositorio de métricas de mAP, precisión, recall, matriz de confusión, evaluación en un conjunto etiquetado, ni métricas por clase o subgrupo. No se afirma calidad predictiva ni representatividad demográfica.

## Limitaciones y riesgos conocidos

- La entrada de benchmark es sintética cuando no se proporciona una imagen; no permite inferir calidad de detección en producción.
- No hay evaluación documentada en un conjunto de prueba representativo ni desglose por clase, contexto o grupo.
- El resize directo a 640 × 640 deforma imágenes no cuadradas; puede afectar a las predicciones.
- La latencia informada corresponde a CPU en el entorno del benchmark. No describe WebGPU, WASM en navegador ni todos los dispositivos.
- La salida tiene un máximo fijo de 1000 filas y requiere interpretación compatible con el formato end-to-end descrito.
- El umbral de confianza afecta al número de detecciones y no constituye por sí solo una garantía de precisión.
- La aplicación depende de capacidades de navegador, permisos de cámara cuando se usa webcam, y compatibilidad del runtime ONNX Runtime Web.

## Privacidad

En la ruta de inferencia del demo, las imágenes seleccionadas y los frames de webcam se procesan en el navegador mediante canvas y el runtime ONNX Runtime Web. La webcam requiere permiso explícito del navegador. El código de inferencia inspeccionado no envía las imágenes a un servicio de inferencia remoto ni implementa telemetría de imágenes.

El navegador sí descarga el modelo y los recursos estáticos desde el sitio. Esta descripción del código no constituye una garantía sobre registros del hosting, extensiones del navegador, dispositivo, red u otros componentes externos. Quien despliegue o integre la aplicación debe revisar esas capas y comunicar claramente cualquier cambio de tratamiento de datos.

## Sesgo y equidad

No hay en el repositorio un análisis de sesgo, métricas de equidad, evaluación por subgrupos ni documentación verificable sobre la composición del conjunto de entrenamiento. La lista de clases de la aplicación contiene 80 etiquetas COCO, pero eso no demuestra cobertura o rendimiento uniforme entre personas, entornos, condiciones de captura u objetos.

Antes de cualquier uso más allá de demostración, se necesita definir una población y contexto de evaluación, obtener datos representativos y etiquetados con salvaguardas apropiadas, y medir errores y posibles disparidades por subgrupo. No deben inferirse atributos sensibles ni tomar decisiones sobre personas a partir de las detecciones.

## Monitoreo y plan de reevaluación

El pipeline actual genera un reporte de benchmark, registra parámetros y métricas en MLflow en el entorno donde se ejecuta, y aplica el Quality Gate a tamaño, latencia CPU media y formato NMS-free. La interfaz muestra backend seleccionado, latencia de inferencia, FPS derivado y número de detecciones. No se documentan monitoreo de producción, alertas, detección de drift ni recolección de feedback.

Antes de ampliar el uso, el plan recomendado es:

1. Evaluar el artefacto con un conjunto de validación etiquetado y representativo del contexto previsto; reportar mAP, precisión, recall y resultados por clase y subgrupo cuando sea pertinente y lícito.
2. Medir latencia y fallos en navegadores y dispositivos objetivo, por separado para WebGPU y WASM, registrando versiones de runtime y hardware sin recopilar imágenes personales.
3. Versionar modelo, configuración, conjunto de evaluación y resultados; repetir la evaluación ante cambios de pesos, exportación, runtime o datos.
4. Definir responsables, umbrales de aceptación, revisión periódica y un proceso para investigar errores y retirar o revertir una versión si no cumple los criterios.
5. Mantener cualquier telemetría futura desactivada por defecto salvo justificación, minimización de datos, transparencia y revisión de privacidad.

## Fuentes del repositorio

- `models/model_metadata.json`
- `docs/benchmark_report.json`
- `configs/export.yaml`
- `configs/quality_gate.yaml`
- `src/cv_mlops/validate_onnx.py`
- `src/cv_mlops/benchmark_mlflow.py`
- `web/src/yolo.ts`
- `web/src/main.ts`
- `web/src/cocoLabels.ts`