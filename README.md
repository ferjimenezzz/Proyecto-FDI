# ==============================================================================
# PROYECTO 10: DETECTOR INTELIGENTE DE DEFECTOS SUPERFICIALES EN PIEZAS INDUSTRIALES
# INSTITUCIÓN: UNIVERSIDAD TECNOLÓGICA DE QUERÉTARO (UTEQ)
# INGENIERÍA EN TECNOLOGÍAS DE LA INFORMACIÓN E INNOVACIÓN DIGITAL
# ASIGNATURA: FUNDAMENTOS DE INTELIGENCIA ARTIFICIAL
# ==============================================================================

## 1. Resumen Ejecutivo y Alcance
Este repositorio contiene la implementación integral del prototipo interactivo desarrollado en **Python + Gradio** para el **Proyecto 10: Detector inteligente de defectos superficiales en piezas industriales**.

El sistema cumple rigurosamente con los requisitos de la **Primera Etapa (Planteamiento conceptual, recorrido de interfaz y triaje heurístico)**, incorporando una arquitectura limpia desacoplada (**SOLID / Strategy Pattern**) que deja el pipeline completamente preparado para conectar el modelo de **Deep Learning (CNN / YOLO / ONNX)** en la **Fase 2** sin requerir modificaciones en la interfaz ni en el motor de negocio.

---

## 2. Arquitectura del Sistema (Enfoque Híbrido)

Conforme a lo especificado en la Sección 7.2 del Reporte Técnico de la UTEQ:

```
[ Fotografía JPG/PNG ] + [ Lote, ID, Criticidad ]
               │
               ▼
┌────────────────────────────────────────────────────────┐
│ 1. PIPELINE DE PREPROCESAMIENTO (ImagePreprocessor)    │
│    - Conversión a Escala de Grises ('L')               │
│    - Normalización canónica a 200x200 px (Dataset NEU) │
│    - Tensor flotante [0.0, 1.0] listo para CNN         │
│    - Métricas estadísticas de contraste y luminancia   │
└──────────────────────────────────┬─────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────┐
│ 2. COMPONENTE PERCEPTUAL (BaseDefectClassifier)        │
│    ├─ MockDefectClassifier (Activo en Fase 1)          │
│    │  Inferencia probabilística calibrada y consistente│
│    └─ Phase2DeepLearningClassifier (Slot Fase 2)       │
│       Inyección directa de pesos PyTorch / ONNX        │
└──────────────────────────────────┬─────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────┐
│ 3. MOTOR DETERMINISTA DE REGLAS (TriageRuleEngine)     │
│    - Cruce: Defecto + Confianza + Criticidad           │
│    - Matriz de Políticas de Calidad IF-THEN            │
│    - Asignación de Prioridad: Baja, Media, Alta, Urgente│
│    - Generación de Prescripción Operativa de Piso      │
└──────────────────────────────────┬─────────────────────┘
                                   │
                                   ▼
┌────────────────────────────────────────────────────────┐
│ 4. INTERFAZ GRADIO (Material Design Industrial Dark)   │
│    - Paneles de control y visualización de resultados  │
│    - Botones: Analizar, Calcular prioridad, Nueva pieza│
│    - Telemetría y auditoría de trazabilidad en JSON    │
└────────────────────────────────────────────────────────┘
```

---

## 3. Estructura del Proyecto

```
Proyecto FDI/
├── core/
│   ├── __init__.py            # Exportación unificada de paquetes
│   ├── schemas.py             # Enums tipados, DefectPrediction y TriageResult
│   ├── preprocessor.py        # Normalización a 200x200 px y escala de grises (NEU)
│   ├── classifier.py          # Patrón Strategy: Mock Fase 1 y CNN Fase 2
│   ├── rules_engine.py        # Motor determinista de reglas IF-THEN
│   └── sample_generator.py    # Generador de especímenes sintéticos de prueba
├── samples/                   # Especímenes sintéticos generados (200x200 px)
│   ├── muestra_grieta.png
│   ├── muestra_picadura.png
│   ├── muestra_rayadura.png
│   └── muestra_conforme.png
├── app.py                     # Aplicación principal Gradio Blocks
└── README.md                  # Documentación técnica exhaustiva
```

---

## 4. Requisitos y Puesta en Marcha

### Prerrequisitos
* Python 3.10 o superior (compatible con Python 3.13 / 3.14).
* Paquetes de dependencias: `gradio`, `pillow`, `numpy` y `onnxruntime` (ver `requirements.txt`).

### Instalación
```bash
python -m pip install -r requirements.txt
```

### Ejecución de la Aplicación
Para iniciar el servidor local de Gradio:
```bash
python app.py
```

La interfaz se desplegará localmente en:
`http://127.0.0.1:7860`

---

## 5. Recorrido de Operación (Workflow del Inspector)

1. **Carga de Espécimen:**
   * El usuario arrastra o selecciona una fotografía en la caja `Fotografía de la Pieza` (o hace clic sobre cualquiera de los ejemplos precargados en la parte inferior).
2. **Contexto de Producción:**
   * Se registra el `Código / Lote` (ej. `LOT-2026-X4B`).
   * Se asigna el `ID Prueba` (ej. `TST-00101`).
   * Se selecciona la `Criticidad del Componente`: `Baja`, `Media` o `Crítica`.
3. **Ejecución del Análisis:**
   * Clic en **`🔍 Analizar superficie`**: el clasificador genera el `Defecto Estimado` y la `Confianza (%)`, evaluando de inmediato la prioridad y recomendación.
4. **Recálculo Heurístico Independiente (Sección 7.4):**
   * Si el operador modifica la criticidad de la pieza sin alterar la imagen, puede pulsar **`⚖️ Calcular prioridad`** para re-evaluar la decisión determinista al instante.
5. **Reinicio de Ciclo:**
   * El botón **`🔄 Nueva pieza`** limpia todos los campos y restaura el formulario a su estado de espera.

---

## 6. Fase 2: Clasificador CNN real (GC10-DET)

El componente perceptual ya no es simulado: una red convolucional entrenada en Google Colab con el dataset
**GC10-DET** (Kaggle: `zhangyunsheng/defects-class-and-location`; 2,294 fotos de lámina de acero, 10 tipos de defecto)
se exporta a ONNX y se ejecuta con `onnxruntime` dentro de `Phase2DeepLearningClassifier`.

* **Notebook:** `notebooks/Proyecto10_Fase2_Entrenamiento_CNN.ipynb`. Compara una CNN propia v1 (línea base), una CNN propia v2 (mejorada) y ResNet18 preentrenada.
* **Clases (11):** Perforación, Línea de soldadura, Hueco en media luna, Mancha de agua, Mancha de aceite, Mancha sedosa, Inclusión, Picadura de laminado, Pliegue, Doblez de cintura y Superficie Conforme. La clase Conforme se obtiene de zonas de las fotos sin defectos anotados.
* **Entrada:** tensor `(N, 1, 200, 200)` en [0, 1], exactamente el que genera `ImagePreprocessor`.
* **Fotos grandes:** se analizan por secciones cuadradas (ventana deslizante en dos escalas) y se reporta la sección con mayor probabilidad de defecto. Sus coordenadas quedan en la auditoría JSON (`region_analizada_xyxy`).
* **Motor de reglas:** los defectos se agrupan por severidad (Estructural, Material, Proceso y Cosmético) y se cruzan con la criticidad del componente.

### Resultados (conjunto de prueba GC10, 595 recortes de fotos nunca vistas)
| Modelo | Exactitud | F1 macro |
|---|---|---|
| CNN propia v1 (línea base) | ~66% (val) | 48.4% |
| CNN propia v2 (mejorada) | 81.5% | 78.2% |
| ResNet18 preentrenada | 88.6% | 84.8% |
| EfficientNet-B2 (datos ampliados + TTA) | 89.2% | n/d |
| **Ensamble CNN v2 + ResNet18 + EfficientNet-B2 + TTA (modelo activo)** | **90.9%** | **87.8%** |

* **Decisión híbrida:** con un umbral de confianza de 50%, calibrado en validación, el sistema decide solo el ~87% de los casos con ~96% de exactitud. El resto se marca para revisión humana (`requires_human_authorization`).
* **Experimento descartado:** agregar NEU (Inclusion y Pitted surface) no mejoró el resultado (90.8% contra 90.9%). La base `alex000kim/gc10det` se descartó porque es un duplicado de GC10.
* **Archivos de pesos:** `weights/defect_classifier.onnx` (ensamble, 83.5 MB) y `weights/cnn_v2_propia.onnx` (CNN propia sola, 7.5 MB).

### Activación
1. Copie `weights/defect_classifier.onnx` y `weights/defect_classifier.json` (generados por el notebook) a la carpeta `weights/` del proyecto.
2. Instale las dependencias: `python -m pip install -r requirements.txt`.
3. Ejecute `python app.py`. Si los pesos existen, la app usa la CNN real automáticamente; si no, recurre al simulador de la Fase 1.


## 7. Funciones de la interfaz (Etapa 2)
* **Análisis automático:** al cargar la foto se clasifica sola y se generan el lote y el ID de prueba.
* **Varios defectos por foto:** la foto se analiza por secciones; las secciones vecinas con la misma clase se unen en un solo recuadro numerado, coloreado según su prioridad. El resultado principal es el defecto más grave.
* **Explicabilidad (CAM):** el modelo ONNX trae una segunda salida `cam` (mapa de activación de clase de ResNet18). La app la pinta como mapa de calor sobre la foto y se puede ocultar con una casilla.
* **Alertas:** la decisión es automática con confianza ≥ 50% (~96% de exactitud); por debajo, la pieza pasa a un inspector.
* **Bitácora persistente:** cada inspección se guarda en **Supabase**, en la tabla `inspecciones` (ver `docs/supabase_schema.sql`), con la URL y la clave publicable en `.env` (ver `.env.example`). Sin `.env`, o si falla la red, se guarda en `data/inspecciones.db` (SQLite). La pestaña *Historial guardado* muestra los registros y permite **exportar un reporte CSV**.
* **Fotos de cada prueba:** cada foto analizada se guarda en `uploads/`: la original (`AAAAMMDD_HHMMSS_TST-xxxxx_id.png`) y la anotada (`..._resultado.png`). La base de datos registra sus rutas (`imagen_url`, `imagen_resultado_url`). En *Historial guardado*, al hacer clic en una fila se ven los resultados y las fotos de esa prueba.
