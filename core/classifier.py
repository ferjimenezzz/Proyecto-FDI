# ==============================================================================
# PROYECTO 10: DETECTOR INTELIGENTE DE DEFECTOS SUPERFICIALES EN PIEZAS INDUSTRIALES
# INSTITUCIÓN: UNIVERSIDAD TECNOLÓGICA DE QUERÉTARO (UTEQ)
# MODULO: core/classifier.py
# ==============================================================================
# RESUMEN DEL ARCHIVO:
# Este módulo implementa la arquitectura de clasificación perceptual desacoplada
# mediante el patrón de diseño Strategy (Inversión de Dependencias - SOLID).
# Provee una interfaz abstracta (BaseDefectClassifier) y dos implementaciones:
# 1. MockDefectClassifier: Cumple la rúbrica de la Etapa 1 mediante inferencia
#    simulada calibrada y determinista a partir de características estadísticas.
# 2. Phase2DeepLearningClassifier: CNN real entrenada con GC10-DET, cargada desde
#    ONNX (weights/defect_classifier.onnx) con onnxruntime.
# ==============================================================================

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, List, Tuple
import hashlib
import json
import os
import numpy as np
from PIL import Image

from core.schemas import DefectCategory, DefectPrediction
from core.preprocessor import ImagePreprocessor


class BaseDefectClassifier(ABC):
    """
    Contrato abstracto que define la firma requerida para cualquier motor
    de clasificación perceptual de defectos superficiales.
    """

    @abstractmethod
    def predict(self, image_input: Any) -> DefectPrediction:
        """
        Método abstracto de inferencia perceptual.

        :param image_input: Fotografía de la superficie metálica (PIL, ndarray o path).
        :type image_input: Any
        :return: Instancia de DefectPrediction con clase y nivel de confianza.
        :rtype: DefectPrediction
        """
        pass


class MockDefectClassifier(BaseDefectClassifier):
    """
    Clasificador simulado de Fase 1.
    Genera resultados realistas basados en el análisis estadístico de luminancia
    y textura de la imagen para asegurar una demostración consistente y reproducible
    en la evaluación académica.
    """

    def __init__(self, preprocessor: Optional[ImagePreprocessor] = None):
        """
        Inicializa el clasificador inyectando el preprocesador de imágenes.

        :param preprocessor: Instancia configurada de ImagePreprocessor.
        :type preprocessor: Optional[ImagePreprocessor]
        """
        # Inyección de dependencia o inicialización por defecto
        self.preprocessor = preprocessor or ImagePreprocessor()

    def predict(self, image_input: Any) -> DefectPrediction:
        """
        Ejecuta la inferencia simulada sobre la imagen del espécimen.
        Analiza métricas de contraste y genera una distribución de probabilidades
        coherente con las anomalías superficiales.

        :param image_input: Fotografía de la superficie metálica.
        :type image_input: Any
        :return: Predicción simulada con clase estimada y porcentaje de confianza.
        :rtype: DefectPrediction
        """
        # Validación y carga inicial de la imagen
        pil_img = self.preprocessor.validate_and_load(image_input)

        # Preprocesamiento de la imagen al estándar NEU (200x200 escala de grises)
        proc_data = self.preprocessor.preprocess_for_inference(pil_img)
        std_contrast = proc_data["std_contrast"]
        mean_lum = proc_data["mean_luminance"]

        # Generación de una semilla pseudo-determinista a partir del hash de los píxeles
        # Esto asegura que la misma fotografía siempre produzca la misma predicción consistente
        img_bytes = pil_img.tobytes()
        hash_digest = hashlib.sha256(img_bytes).hexdigest()
        seed_value = int(hash_digest[:8], 16)
        rng = np.random.RandomState(seed_value)

        # Matriz de decisión heurística para asignación de clases simuladas:
        # Superficies con muy baja varianza de contraste tienden a clasificarse como conforme
        if std_contrast < 12.0:
            predicted_class = DefectCategory.SUPERFICIE_CONFORME
            confidence = float(rng.uniform(92.0, 98.8))
        elif std_contrast > 45.0:
            # Contrastes muy altos o bordes filosos correlacionan con defectos estructurales
            candidate_classes = [DefectCategory.PERFORACION, DefectCategory.HUECO_MEDIA_LUNA,
                                 DefectCategory.PLIEGUE, DefectCategory.DOBLEZ_CINTURA]
            predicted_class = candidate_classes[rng.randint(0, len(candidate_classes))]
            confidence = float(rng.uniform(88.0, 96.5))
        elif std_contrast > 28.0:
            # Variaciones intermedias correlacionan con defectos de material o líneas de proceso
            candidate_classes = [DefectCategory.INCLUSION, DefectCategory.PICADURA_LAMINADO,
                                 DefectCategory.LINEA_SOLDADURA]
            predicted_class = candidate_classes[rng.randint(0, len(candidate_classes))]
            confidence = float(rng.uniform(86.0, 94.8))
        else:
            # Selección balanceada sobre todas las clases posibles
            all_classes = list(DefectCategory)
            predicted_class = all_classes[rng.randint(0, len(all_classes))]
            confidence = float(rng.uniform(85.0, 95.0))

        # Si las condiciones de iluminación fueron deficientes, se castiga la confianza
        if proc_data["is_poor_lighting"]:
            confidence = max(50.0, confidence - 15.0)

        # Construcción de la distribución de probabilidades simulada (Softmax simulado)
        raw_probs = {}
        remaining_prob = 100.0 - confidence
        other_classes = [c for c in DefectCategory if c != predicted_class]
        sub_probs = rng.dirichlet(np.ones(len(other_classes))) * remaining_prob

        # Asignación de la probabilidad dominante
        raw_probs[predicted_class.value] = confidence
        for idx, cls_obj in enumerate(other_classes):
            raw_probs[cls_obj.value] = float(sub_probs[idx])

        # Retorno de la estructura DefectPrediction cumpliendo el contrato
        return DefectPrediction(
            defect_class=predicted_class,
            confidence=round(confidence, 2),
            raw_probabilities=raw_probs,
            is_simulated=True
        )


class Phase2DeepLearningClassifier(BaseDefectClassifier):
    """
    Clasificador real de la Fase 2: red neuronal convolucional entrenada con
    GC10-DET (ver notebook Proyecto10_Fase2_Entrenamiento_CNN.ipynb) y exportada a ONNX.

    Entrada de la red: tensor (N, 1, 200, 200) en [0, 1], exactamente el que produce
    ImagePreprocessor. Salida: logits de las 11 clases en el orden de DefectCategory.

    Las fotos de lámina completas (p. ej. 2048x1000) contienen defectos pequeños que se
    perderían al reducir toda la foto a 200x200, así que en imágenes grandes se analiza
    por secciones cuadradas (ventana deslizante en dos escalas) y se reporta la sección
    con mayor probabilidad de defecto.
    """

    DEFAULT_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                      "weights", "defect_classifier.onnx")
    TILE_THRESHOLD_PX: int = 400        # a partir de este lado se analiza por secciones
    DEFECT_DECISION_THRESHOLD: float = 0.5   # prob. mínima de "no conforme" para reportar defecto
    MAX_DETECTIONS: int = 6                  # máximo de defectos distintos que se reportan por foto

    def __init__(self, model_path: Optional[str] = None):
        """
        Inicializa el adaptador para inferencia de redes neuronales.

        :param model_path: Ruta al archivo de pesos entrenados (.onnx).
        :type model_path: Optional[str]
        """
        self.model_path = model_path or self.DEFAULT_MODEL_PATH
        self.preprocessor = ImagePreprocessor()
        self.session = None
        self.input_name = "input"
        self.model_name = "CNN Fase 2"
        self.confidence_threshold: Optional[float] = None   # umbral calibrado (en %), si el modelo lo trae
        self.meta: Dict[str, Any] = {}                       # metadatos del modelo (exactitud, clases, etc.)
        self.is_loaded = False
        self.classes = list(DefectCategory)
        if os.path.exists(self.model_path):
            self._load_weights(self.model_path)

    def _load_weights(self, path: str) -> None:
        """
        Carga el grafo computacional ONNX y sus metadatos (clases y nombre del modelo).

        :param path: Ruta en el sistema de archivos al artefacto del modelo.
        :type path: str
        """
        import onnxruntime as ort
        self.session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        meta_path = os.path.splitext(path)[0] + ".json"
        if os.path.exists(meta_path):
            with open(meta_path, encoding="utf-8") as fh:
                meta = json.load(fh)
            self.model_name = f"{meta.get('model', 'CNN')} (GC10-DET)"
            self.confidence_threshold = meta.get("confidence_threshold")
            self.meta = meta
            names_es = meta.get("classes_es")
            if names_es:
                self.classes = [DefectCategory(n) for n in names_es]
        n_out = self.session.get_outputs()[0].shape[-1]
        if isinstance(n_out, int) and n_out != len(self.classes):
            raise ValueError(f"El modelo produce {n_out} clases pero se esperaban {len(self.classes)}.")
        self.is_loaded = True

    def _tiles(self, img: Image.Image) -> List[Tuple[int, int, int, int]]:
        """
        Genera las regiones (x0, y0, x1, y1) a analizar: la imagen completa y, si es grande,
        cuadros del lado menor y de la mitad del lado menor con traslape del 50%.
        """
        W, H = img.size
        regions = [(0, 0, W, H)]
        if max(W, H) < self.TILE_THRESHOLD_PX:
            return regions
        base = min(W, H)
        for side in (base, base // 2):
            if side < 160:
                continue
            step = max(1, side // 2)
            xs = list(range(0, W - side + 1, step)) or [0]
            ys = list(range(0, H - side + 1, step)) or [0]
            if xs[-1] != W - side: xs.append(W - side)
            if ys[-1] != H - side: ys.append(H - side)
            regions += [(x, y, x + side, y + side) for y in ys for x in xs]
        return list(dict.fromkeys(regions))

    @staticmethod
    def _overlap(a: Tuple[int, int, int, int], b: Tuple[int, int, int, int]) -> float:
        """Fracción del recuadro más pequeño que queda cubierta por el otro."""
        ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        area = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
        return (ix * iy) / area if area else 0.0

    def predict(self, image_input: Any) -> DefectPrediction:
        """
        Ejecuta la inferencia de la red neuronal convolucional entrenada.

        Además de la predicción principal devuelve:
        - detections: todos los defectos encontrados en la foto (uno por zona, sin duplicados).
        - heatmap: mapa de activación (CAM) normalizado [0,1] del tamaño de la foto,
          que indica en qué píxeles se fijó la red para decidir.

        :param image_input: Fotografía de la superficie metálica.
        :type image_input: Any
        :return: Predicción inferida por el modelo de visión por computadora.
        :rtype: DefectPrediction
        :raises RuntimeError: Si el archivo de pesos no está disponible.
        """
        if not self.is_loaded:
            raise RuntimeError(
                f"Fase 2 no activada: no se encontró el modelo en '{self.model_path}'. "
                "Ejecute el notebook de entrenamiento y copie la carpeta weights/ al proyecto."
            )

        # 1. Validación y preparación de las regiones a analizar
        pil_img = self.preprocessor.validate_and_load(image_input).convert("L")
        W, H = pil_img.size
        regions = self._tiles(pil_img)
        batch = np.stack([
            self.preprocessor.preprocess_for_inference(pil_img.crop(r))["normalized_tensor"]
            for r in regions
        ])[:, None, :, :].astype(np.float32)                       # (N, 1, 200, 200)

        # 2. Paso hacia adelante (forward pass) y softmax numéricamente estable
        outputs = self.session.run(None, {self.input_name: batch})
        logits = outputs[0] - outputs[0].max(axis=1, keepdims=True)
        cams = outputs[1] if len(outputs) > 1 else None             # (N, 11, 7, 7) si el modelo trae CAM
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)

        # 3. Todas las zonas con defecto (prob. de "no conforme" >= umbral y clase != conforme)
        conf_idx = self.classes.index(DefectCategory.SUPERFICIE_CONFORME)
        p_defect = 1.0 - probs[:, conf_idx]
        candidates = []
        for i in np.argsort(-p_defect):
            cls_idx = int(np.argmax(probs[i]))
            if p_defect[i] < self.DEFECT_DECISION_THRESHOLD or cls_idx == conf_idx:
                continue
            candidates.append((i, cls_idx, float(probs[i, cls_idx])))
        # La imagen completa solo cuenta si no hay zonas más específicas
        specific = [c for c in candidates if regions[c[0]] != (0, 0, W, H)]
        if specific:
            candidates = specific
        # Fusión de zonas: primero las secciones pequeñas (más precisas); las vecinas con la misma
        # clase forman UN solo defecto (recuadro unión). Las secciones grandes solo aportan
        # defectos que no se hayan visto ya en las pequeñas.
        groups: List[Dict[str, Any]] = []
        side = lambda r: r[2] - r[0]
        for i, c, conf in sorted(candidates, key=lambda c: (side(regions[c[0]]), -c[2])):
            r = regions[i]
            merged = False
            for g in groups:
                if g["side"] == side(r) and g["cls"] == c and self._overlap(r, g["box"]) > 0:
                    g["box"] = (min(g["box"][0], r[0]), min(g["box"][1], r[1]),
                                max(g["box"][2], r[2]), max(g["box"][3], r[3]))
                    g["tiles"].append((i, c))
                    if conf > g["conf"]:
                        g["conf"], g["best"] = conf, i
                    merged = True
                    break
                if g["side"] < side(r) and self._overlap(r, g["box"]) > 0.3:
                    merged = True              # zona ya explicada por una sección más precisa
                    break
            if not merged:
                groups.append({"cls": c, "conf": conf, "box": r, "best": i, "tiles": [(i, c)], "side": side(r)})
        # Segunda pasada: unir grupos de la misma clase que terminaron tocándose
        changed = True
        while changed:
            changed = False
            for g1 in groups:
                for g2 in groups:
                    if g1 is not g2 and g1["cls"] == g2["cls"] and g1["side"] == g2["side"] \
                            and self._overlap(g1["box"], g2["box"]) > 0:
                        g1["box"] = (min(g1["box"][0], g2["box"][0]), min(g1["box"][1], g2["box"][1]),
                                     max(g1["box"][2], g2["box"][2]), max(g1["box"][3], g2["box"][3]))
                        g1["tiles"] += g2["tiles"]
                        if g2["conf"] > g1["conf"]:
                            g1["conf"], g1["best"] = g2["conf"], g2["best"]
                        groups.remove(g2)
                        changed = True
                        break
                if changed:
                    break
        groups.sort(key=lambda g: -g["conf"])
        groups = groups[:self.MAX_DETECTIONS]
        kept = [(g["best"], g["cls"], g["conf"]) for g in groups]

        # 4. Predicción principal
        if kept:
            best = kept[0][0]
            region = regions[best]
        else:
            # Ninguna zona muestra defecto: se reporta la evidencia más débil de conformidad
            best = int(np.argmin(probs[:, conf_idx]))
            region = regions[0]
        chosen = probs[best]
        cls_idx = int(np.argmax(chosen))

        detections = [{
            "defect": self.classes[g["cls"]],
            "confidence": round(g["conf"] * 100.0, 2),
            "region": tuple(int(v) for v in g["box"]),
            "probabilities": {cl.value: float(pp) * 100.0 for cl, pp in zip(self.classes, probs[g["best"]])},
        } for g in groups]
        if kept:
            region = groups[0]["box"]

        # 5. Mapa de calor (CAM) de cada zona con defecto, pegado sobre la foto completa
        heatmap = None
        if cams is not None and kept:
            heatmap = np.zeros((H, W), dtype=np.float32)
            for i, c in [t for g in groups for t in g["tiles"]]:
                cam = np.maximum(cams[i, c], 0)
                if cam.max() <= 0:
                    continue
                cam = cam / cam.max()
                x0, y0, x1, y1 = regions[i]
                up = np.array(Image.fromarray((cam * 255).astype(np.uint8)).resize((x1 - x0, y1 - y0),
                                                                                   Image.Resampling.BICUBIC),
                              dtype=np.float32) / 255.0
                heatmap[y0:y1, x0:x1] = np.maximum(heatmap[y0:y1, x0:x1], up)

        return DefectPrediction(
            defect_class=self.classes[cls_idx],
            confidence=round(float(chosen[cls_idx]) * 100.0, 2),
            raw_probabilities={c.value: float(p) * 100.0 for c, p in zip(self.classes, chosen)},
            is_simulated=False,
            region=tuple(int(v) for v in region),
            model_name=self.model_name,
            detections=detections,
            heatmap=heatmap
        )


def build_default_classifier() -> BaseDefectClassifier:
    """
    Devuelve el clasificador real (Fase 2) si existe weights/defect_classifier.onnx y
    onnxruntime está instalado; en caso contrario, el simulador de la Fase 1.
    """
    try:
        clf = Phase2DeepLearningClassifier()
        if clf.is_loaded:
            return clf
    except Exception as exc:  # onnxruntime ausente o modelo inválido
        print(f"[Aviso] No se pudo cargar el modelo de Fase 2: {exc}. Se usa el simulador de Fase 1.")
    return MockDefectClassifier()
