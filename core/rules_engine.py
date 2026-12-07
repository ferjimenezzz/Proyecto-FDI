# ==============================================================================
# PROYECTO 10: DETECTOR INTELIGENTE DE DEFECTOS SUPERFICIALES EN PIEZAS INDUSTRIALES
# INSTITUCIÓN: UNIVERSIDAD TECNOLÓGICA DE QUERÉTARO (UTEQ)
# MODULO: core/rules_engine.py
# ==============================================================================
# RESUMEN DEL ARCHIVO:
# Este módulo implementa el motor determinista de reglas de triaje industrial
# (Sistemas Basados en Conocimiento / Heurísticas de Negocio) conforme al
# enfoque híbrido estipulado en la Sección 7.2 del reporte técnico UTEQ.
# Recibe la clase estimada por el modelo perceptual y su confianza, cruzándolas
# con la criticidad del componente para calcular determinísticamente la
# prioridad de inspección y la prescripción operativa en piso de planta.
# ==============================================================================

from typing import Tuple, Dict, Any, Optional
from core.schemas import (
    DefectCategory,
    ComponentCriticality,
    TriagePriority,
    DefectPrediction,
    TriageResult,
    DefectSeverityGroup,
    DEFECT_SEVERITY_GROUP
)


class TriageRuleEngine:
    """
    Motor de inferencia basado en reglas condicionales (IF-THEN) para la toma
    de decisiones operativas en control de calidad metalmecánica.
    """

    # Umbral mínimo de confianza estadística para decisiones directas
    CONFIDENCE_UNCERTAINTY_THRESHOLD: float = 80.0

    @classmethod
    def evaluate(
        cls,
        prediction: DefectPrediction,
        criticality: ComponentCriticality,
        lot_id: str = "N/A",
        test_id: str = "N/A"
    ) -> TriageResult:
        """
        Ejecuta la evaluación cruzada entre la predicción visual y el contexto de la pieza.

        :param prediction: Resultado de inferencia emitido por el clasificador.
        :type prediction: DefectPrediction
        :param criticality: Nivel de criticidad funcional del componente (Baja, Media, Crítica).
        :type criticality: ComponentCriticality
        :param lot_id: Código identificador del lote de fabricación.
        :type lot_id: str
        :param test_id: Identificador de prueba o caso de inspección.
        :type test_id: str
        :return: Dictamen prescriptivo con prioridad y recomendación de planta.
        :rtype: TriageResult
        """
        defect = prediction.defect_class
        confidence = prediction.confidence
        group = DEFECT_SEVERITY_GROUP.get(defect)
        requires_human_auth = False

        # Regla 1: Superficie Conforme (Sin Defectos Detectados)
        if defect == DefectCategory.SUPERFICIE_CONFORME:
            if confidence >= cls.CONFIDENCE_UNCERTAINTY_THRESHOLD:
                priority = TriagePriority.BAJA
                recommendation = (
                    "Liberar lote para la siguiente estación de maquinado o ensamble. "
                    "Superficie homogénea dentro de tolerancias de rugosidad."
                )
            else:
                # Si la confianza es dudosa aun cuando aparenta estar conforme
                priority = TriagePriority.MEDIA
                requires_human_auth = True
                recommendation = (
                    "Superficie aparentemente conforme pero con baja confianza de sensor (< 80%). "
                    "Se solicita confirmación visual rápida por inspector en línea."
                )

        # Regla 2: Defectos estructurales (perforación, hueco en media luna, pliegue, doblez de cintura)
        elif group == DefectSeverityGroup.ESTRUCTURAL:
            if criticality == ComponentCriticality.CRITICA:
                priority = TriagePriority.URGENTE
                requires_human_auth = True
                recommendation = (
                    f"ALERTA CRÍTICA: {defect.value} detectado en componente de alta responsabilidad. "
                    "Discontinuidad o deformación estructural de la lámina. Detener procesamiento inmediatamente, "
                    "poner el lote en cuarentena y remitir a laboratorio de NDT (ultrasonido / líquidos penetrantes)."
                )
            elif criticality == ComponentCriticality.MEDIA:
                priority = TriagePriority.ALTA
                requires_human_auth = True
                recommendation = (
                    f"Prioridad Alta: {defect.value} en componente de criticidad media. "
                    "Segregar la sección afectada, detener flujo continuo y notificar al supervisor de calidad."
                )
            else:  # Criticidad Baja
                priority = TriagePriority.MEDIA
                recommendation = (
                    f"{defect.value} en pieza no crítica. Separar la sección para inspección visual "
                    "y evaluar posible tolerancia dimensional antes de rechazo definitivo."
                )

        # Regla 3: Defectos de material (inclusión, picadura de laminado)
        elif group == DefectSeverityGroup.MATERIAL:
            if criticality == ComponentCriticality.CRITICA:
                priority = TriagePriority.ALTA
                requires_human_auth = True
                recommendation = (
                    f"{defect.value} en componente crítico. Posible concentrador de esfuerzos y riesgo de fatiga. "
                    "Separar espécimen para medición de profundidad con rugosímetro / perfilómetro óptico."
                )
            elif criticality == ComponentCriticality.MEDIA:
                priority = TriagePriority.MEDIA
                recommendation = (
                    f"{defect.value} localizada. Derivar a inspección intermedia para validar "
                    "si el defecto desaparece en la fase posterior de rectificado o pulido."
                )
            else:
                priority = TriagePriority.BAJA
                recommendation = (
                    f"{defect.value} menor tolerable en pieza de baja criticidad. "
                    "Aprobar con observación en bitácora de lote."
                )

        # Regla 4: Marcas de proceso (línea de soldadura entre bobinas)
        elif group == DefectSeverityGroup.PROCESO:
            if criticality == ComponentCriticality.CRITICA:
                priority = TriagePriority.ALTA
                recommendation = (
                    "Línea de soldadura de unión de bobinas en material para componente crítico. "
                    "Cortar y descartar la sección de la costura antes del troquelado."
                )
            elif criticality == ComponentCriticality.MEDIA:
                priority = TriagePriority.MEDIA
                recommendation = (
                    "Línea de soldadura detectada. Marcar la sección y verificar que el corte de "
                    "costura se realice según el plan de producción."
                )
            else:
                priority = TriagePriority.BAJA
                recommendation = (
                    "Línea de soldadura en pieza de baja criticidad. Registrar en bitácora y continuar flujo."
                )

        # Regla 5: Defectos cosméticos (manchas de agua, aceite o sedosas)
        elif group == DefectSeverityGroup.COSMETICO:
            if criticality == ComponentCriticality.CRITICA:
                priority = TriagePriority.ALTA
                recommendation = (
                    f"{defect.value} en componente de alta exigencia. Enviar a estación de limpieza / desengrase "
                    "y re-inspeccionar: la mancha puede ocultar defectos o afectar recubrimientos."
                )
            elif criticality == ComponentCriticality.MEDIA:
                priority = TriagePriority.MEDIA
                recommendation = (
                    f"{defect.value} superficial. Derivar a limpieza estándar. "
                    "No requiere cuarentena de lote."
                )
            else:
                priority = TriagePriority.BAJA
                recommendation = (
                    f"{defect.value} estética no funcional. Liberar pieza para continuar con el flujo normal de producción."
                )

        # Fallback de seguridad operativa
        else:
            priority = TriagePriority.MEDIA
            requires_human_auth = True
            recommendation = (
                "Anomalía no catalogada. Requerir evaluación manual exhaustiva por el jefe de turno de calidad."
            )

        # Modificador Heurístico por Umbral de Incertidumbre
        # Si la confianza del modelo es menor al umbral, la decisión no se automatiza:
        # se exige validación humana y una prioridad mínima Media.
        # (Umbral por defecto 80%; con el modelo real se calibra en validación, ver weights/*.json)
        if confidence < cls.CONFIDENCE_UNCERTAINTY_THRESHOLD and defect != DefectCategory.SUPERFICIE_CONFORME:
            requires_human_auth = True
            if priority == TriagePriority.BAJA:
                priority = TriagePriority.MEDIA
                recommendation += " [NOTA TÉCNICA: Se eleva a prioridad Media por baja certidumbre del modelo]."
            else:
                recommendation += " [NOTA TÉCNICA: Confianza baja del modelo; confirmar el tipo de defecto visualmente]."

        return TriageResult(
            defect_category=defect,
            confidence=confidence,
            criticality=criticality,
            priority=priority,
            recommendation=recommendation,
            requires_human_authorization=requires_human_auth,
            lot_id=lot_id or "SIN-LOTE",
            test_id=test_id or "N/A"
        )

