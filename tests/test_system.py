# ==============================================================================
# PROYECTO 10: DETECTOR INTELIGENTE DE DEFECTOS SUPERFICIALES EN PIEZAS INDUSTRIALES
# INSTITUCIÓN: UNIVERSIDAD TECNOLÓGICA DE QUERÉTARO (UTEQ)
# MODULO: tests/test_system.py
# ==============================================================================
# RESUMEN DEL ARCHIVO:
# Suite integral de pruebas unitarias y de integración para validar la robustez
# matemática y lógica de todo el sistema de inspección:
# 1. Pipeline de preprocesamiento de imágenes (ImagePreprocessor).
# 2. Motor perceptual desacoplado (MockDefectClassifier).
# 3. Motor determinista de reglas heurísticas de triaje (TriageRuleEngine).
# 4. Controladores de eventos de la interfaz Gradio (Callbacks de app.py).
# ==============================================================================

import os
import unittest
import numpy as np
from PIL import Image

from core.schemas import (
    DefectCategory,
    ComponentCriticality,
    TriagePriority,
    DefectPrediction,
    TriageResult,
    DEFECT_SEVERITY_GROUP
)
from core.preprocessor import ImagePreprocessor
from core.classifier import MockDefectClassifier, Phase2DeepLearningClassifier
from core.rules_engine import TriageRuleEngine
import app


class TestImagePreprocessor(unittest.TestCase):
    """
    Pruebas unitarias para el componente de normalización y transformación de imágenes.
    """

    def setUp(self):
        """Inicializa una instancia limpia del preprocesador antes de cada prueba."""
        self.preprocessor = ImagePreprocessor(target_size=(200, 200))

    def test_null_input_raises_value_error(self):
        """Verifica que suministrar None levante una excepción controlada."""
        with self.assertRaises(ValueError):
            self.preprocessor.validate_and_load(None)

    def test_numpy_array_conversion(self):
        """Verifica que una matriz NumPy RGB se convierta correctamente a PIL.Image."""
        dummy_array = np.zeros((100, 100, 3), dtype=np.uint8)
        img = self.preprocessor.validate_and_load(dummy_array)
        self.assertIsInstance(img, Image.Image)

    def test_gradio_dict_payload_conversion(self):
        """Verifica que diccionarios estructurados de Gradio (editor de capas) sean procesados."""
        dummy_pil = Image.new("RGB", (50, 50), color="gray")
        dict_payload = {"composite": dummy_pil, "background": None}
        loaded = self.preprocessor.validate_and_load(dict_payload)
        self.assertEqual(loaded.size, (50, 50))

    def test_canonical_dimensions_and_normalization(self):
        """Verifica que la salida preprocesada cumpla con el estándar NEU (200x200, escala de grises [0, 1])."""
        raw_image = Image.new("RGB", (450, 300), color="blue")
        result = self.preprocessor.preprocess_for_inference(raw_image)

        self.assertEqual(result["dimensions"], (200, 200))
        self.assertEqual(result["processed_pil"].size, (200, 200))
        self.assertEqual(result["processed_pil"].mode, "L")

        tensor = result["normalized_tensor"]
        self.assertEqual(tensor.shape, (200, 200))
        self.assertTrue(0.0 <= np.min(tensor) <= np.max(tensor) <= 1.0)


class TestMockDefectClassifier(unittest.TestCase):
    """
    Pruebas unitarias para el clasificador simulado calibrado de Fase 1.
    """

    def setUp(self):
        """Inicializa el clasificador y una imagen de prueba."""
        self.classifier = MockDefectClassifier()
        self.test_img = Image.new("L", (200, 200), color=128)

    def test_prediction_output_structure(self):
        """Verifica que la salida sea una instancia válida de DefectPrediction."""
        pred = self.classifier.predict(self.test_img)
        self.assertIsInstance(pred, DefectPrediction)
        self.assertIsInstance(pred.defect_class, DefectCategory)
        self.assertTrue(0.0 <= pred.confidence <= 100.0)
        self.assertTrue(pred.is_simulated)

    def test_reproducibility_by_pixel_hash(self):
        """Verifica que la misma imagen produzca exactamente la misma predicción consistente."""
        pred_1 = self.classifier.predict(self.test_img)
        pred_2 = self.classifier.predict(self.test_img)
        self.assertEqual(pred_1.defect_class, pred_2.defect_class)
        self.assertEqual(pred_1.confidence, pred_2.confidence)

    def test_probability_distribution_sum(self):
        """Verifica que la suma de las probabilidades simuladas sea aproximadamente 100%."""
        pred = self.classifier.predict(self.test_img)
        total_prob = sum(pred.raw_probabilities.values())
        self.assertAlmostEqual(total_prob, 100.0, places=1)


class TestTriageRuleEngine(unittest.TestCase):
    """
    Pruebas unitarias para el motor determinista de reglas heurísticas de triaje.
    """

    def setUp(self):
        """Fija el umbral por defecto (80%): la app puede cambiarlo al cargar el modelo real."""
        self._prev = TriageRuleEngine.CONFIDENCE_UNCERTAINTY_THRESHOLD
        TriageRuleEngine.CONFIDENCE_UNCERTAINTY_THRESHOLD = 80.0

    def tearDown(self):
        TriageRuleEngine.CONFIDENCE_UNCERTAINTY_THRESHOLD = self._prev

    def test_low_confidence_defect_requires_review(self):
        """Un defecto con confianza bajo el umbral siempre exige validación humana."""
        pred = DefectPrediction(defect_class=DefectCategory.MANCHA_AGUA, confidence=60.0)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.MEDIA)
        self.assertTrue(triage.requires_human_authorization)

    def test_conforming_surface_high_confidence(self):
        """Superficie conforme con alta confianza debe prescribir Prioridad Baja y liberación."""
        pred = DefectPrediction(defect_class=DefectCategory.SUPERFICIE_CONFORME, confidence=95.0)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.CRITICA)

        self.assertEqual(triage.priority, TriagePriority.BAJA)
        self.assertIn("Liberar lote", triage.recommendation)
        self.assertFalse(triage.requires_human_authorization)

    def test_crack_on_critical_component(self):
        """Defecto estructural (hueco en media luna) en componente crítico: Urgente, cuarentena y firma."""
        pred = DefectPrediction(defect_class=DefectCategory.HUECO_MEDIA_LUNA, confidence=94.0)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.CRITICA)

        self.assertEqual(triage.priority, TriagePriority.URGENTE)
        self.assertTrue(triage.requires_human_authorization)
        self.assertIn("cuarentena", triage.recommendation.lower())

    def test_crack_on_medium_criticality(self):
        """Defecto estructural (pliegue) en componente de criticidad media debe prescribir Prioridad Alta."""
        pred = DefectPrediction(defect_class=DefectCategory.PLIEGUE, confidence=92.0)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.MEDIA)

        self.assertEqual(triage.priority, TriagePriority.ALTA)
        self.assertTrue(triage.requires_human_authorization)

    def test_scratch_on_low_criticality(self):
        """Mancha (defecto cosmético) en componente no crítico debe asignarse como Prioridad Baja."""
        pred = DefectPrediction(defect_class=DefectCategory.MANCHA_ACEITE, confidence=91.0)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.BAJA)

        self.assertEqual(triage.priority, TriagePriority.BAJA)
        self.assertIn("Liberar pieza", triage.recommendation)

    def test_low_confidence_escalation(self):
        """Confianza menor al umbral de incertidumbre (80%) debe escalar supervisión humana."""
        pred = DefectPrediction(defect_class=DefectCategory.SUPERFICIE_CONFORME, confidence=72.0)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.BAJA)

        self.assertEqual(triage.priority, TriagePriority.MEDIA)
        self.assertTrue(triage.requires_human_authorization)


class TestSeverityGroups(unittest.TestCase):
    """
    Verifica que todas las categorías tengan grupo de severidad y que el motor de reglas
    produzca un dictamen válido para cualquier combinación defecto x criticidad.
    """

    def test_every_category_has_group(self):
        for cat in DefectCategory:
            self.assertIn(cat, DEFECT_SEVERITY_GROUP)

    def test_all_combinations_produce_result(self):
        for cat in DefectCategory:
            for crit in ComponentCriticality:
                triage = TriageRuleEngine.evaluate(DefectPrediction(defect_class=cat, confidence=90.0), crit)
                self.assertIsInstance(triage.priority, TriagePriority)
                self.assertNotIn("no catalogada", triage.recommendation)

    def test_material_defect_on_critical_component(self):
        pred = DefectPrediction(defect_class=DefectCategory.INCLUSION, confidence=93.0)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.CRITICA)
        self.assertEqual(triage.priority, TriagePriority.ALTA)
        self.assertTrue(triage.requires_human_authorization)


@unittest.skipUnless(os.path.exists(Phase2DeepLearningClassifier.DEFAULT_MODEL_PATH),
                     "No hay modelo entrenado en weights/defect_classifier.onnx")
class TestPhase2Classifier(unittest.TestCase):
    """
    Pruebas del clasificador real (CNN exportada a ONNX).
    """

    @classmethod
    def setUpClass(cls):
        cls.clf = Phase2DeepLearningClassifier()

    def test_model_loaded(self):
        self.assertTrue(self.clf.is_loaded)
        self.assertEqual(len(self.clf.classes), len(DefectCategory))

    def test_small_image_prediction(self):
        pred = self.clf.predict(Image.new("L", (200, 200), color=150))
        self.assertIsInstance(pred.defect_class, DefectCategory)
        self.assertFalse(pred.is_simulated)
        self.assertAlmostEqual(sum(pred.raw_probabilities.values()), 100.0, places=1)

    def test_large_image_is_tiled(self):
        regions = self.clf._tiles(Image.new("L", (2048, 1000)))
        self.assertGreater(len(regions), 1)
        pred = self.clf.predict(np.full((1000, 2048), 140, dtype=np.uint8))
        self.assertIsNotNone(pred.region)

    def test_gc10_samples_match_filename(self):
        """Los recortes de muestra de GC10 (si existen) deberían clasificarse en su clase."""
        folder = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "samples", "gc10")
        if not os.path.isdir(folder):
            self.skipTest("Sin muestras GC10")
        names = dict(zip(["punching_hole", "welding_line", "crescent_gap", "water_spot", "oil_spot", "silk_spot",
                          "inclusion", "rolled_pit", "crease", "waist_folding", "conforme"], list(DefectCategory)))
        files = [f for f in os.listdir(folder) if f.startswith("recorte_")]
        hits = sum(self.clf.predict(os.path.join(folder, f)).defect_class == names[f[8:-4]] for f in files)
        self.assertGreaterEqual(hits, len(files) // 2)


class TestAppCallbacks(unittest.TestCase):
    """
    Pruebas de integración sobre los controladores de eventos de Gradio.
    """

    def _analyze(self, image, criticality="Media", stats=None, history=None, counter=0):
        return app.on_image_change(image, "", criticality, history or [], stats or dict(app.EMPTY_STATS), counter)

    def test_no_image_keeps_waiting_state(self):
        """Sin imagen no se analiza nada y la tarjeta queda en espera."""
        out = self._analyze(None)
        self.assertIsNone(out[2])
        self.assertIn("Esperando fotografía", out[4])

    def test_auto_analysis_fills_fields_and_alerts(self):
        """Al cargar una foto se generan lote/ID, se clasifica y se registra en bitácora y contadores."""
        img = Image.new("L", (200, 200), color=150)
        out = self._analyze(img, "Crítica")
        lot, test_id, current, region, card, probs, audit, stats_html, hist, hist2, stats, counter = out[:12]
        self.assertTrue(lot.startswith("LOT-"))
        self.assertEqual(test_id, "TST-00001")
        self.assertIsNotNone(current)
        self.assertIn("alert-banner", card)
        self.assertEqual(len(hist), 1)
        self.assertEqual(stats["total"], 1)
        self.assertEqual(stats["auto"] + stats["inspector"], 1)
        self.assertEqual(counter, 1)

    def test_criticality_change_recomputes_without_double_count(self):
        """Cambiar la criticidad recalcula la prioridad sin contar la pieza dos veces."""
        img = Image.new("L", (200, 200), color=150)
        out = self._analyze(img, "Baja")
        current, hist, stats = out[2], out[8], out[10]
        card, audit, _, hist_new, _, stats_new, current_new, _img = app.on_criticality_change(
            "Crítica", out[0], out[1], current, hist, stats)
        self.assertEqual(stats_new["total"], 1)
        self.assertEqual(len(hist_new), 1)
        self.assertEqual(current_new["triage"].criticality, ComponentCriticality.CRITICA)

    def test_low_confidence_goes_to_inspector(self):
        """Una predicción con confianza bajo el umbral se marca para inspector."""
        pred = DefectPrediction(defect_class=DefectCategory.MANCHA_AGUA, confidence=app.AUTO_THRESHOLD - 5)
        triage = TriageRuleEngine.evaluate(pred, ComponentCriticality.MEDIA)
        self.assertEqual(app.build_alert(pred, triage)["level"], "review")

    def test_select_single_detection(self):
        """Elegir un defecto muestra solo ese: tarjeta, probabilidades y acercamiento de su zona."""
        img = Image.new("L", (2048, 1000), color=140)
        out = self._analyze(img)
        cur = out[2]
        fake = DefectPrediction(defect_class=DefectCategory.PERFORACION, confidence=88.0, region=(100, 100, 400, 400),
                                raw_probabilities={c.value: 0.0 for c in DefectCategory})
        cur = dict(cur, items=[(fake, TriageRuleEngine.evaluate(fake, ComponentCriticality.MEDIA))] + cur["items"])
        choices = app.detection_choices(cur["items"])
        overlay, card, probs, zoom = app.on_select_detection(choices[1], True, cur)
        self.assertIn("Perforación", card)
        self.assertIn("zona seleccionada", card)
        self.assertEqual(app.zoom_crop(img, fake).size, (348, 348))

    def test_images_saved_and_linked_in_db(self):
        """La foto y el resultado se guardan en uploads/ y el registro de la BD apunta a ellos."""
        img = Image.new("L", (300, 300), color=150)
        out = self._analyze(img)
        cur = out[2]
        orig, res = cur["images"]
        self.assertTrue(orig.startswith("uploads/") and res.endswith("_resultado.png"))
        self.assertTrue(os.path.exists(os.path.join(app.UPLOADS_DIR, os.path.basename(orig))))
        rec = app.REPO.get(cur["rec_id"])
        self.assertEqual(rec["imagen_url"], orig)
        self.assertIn("Prueba guardada", app.render_saved_card(rec))
        self.assertIsNotNone(app._open_saved_image(rec["imagen_resultado_url"]))

    def test_reset_form(self):
        """Nueva pieza limpia la foto y los resultados."""
        out = app.on_reset_form()
        self.assertEqual(len(out), 9)
        self.assertIsNone(out[0])


if __name__ == "__main__":
    unittest.main()
