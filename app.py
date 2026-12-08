# ==============================================================================
# PROYECTO 10: DETECTOR INTELIGENTE DE DEFECTOS SUPERFICIALES EN PIEZAS INDUSTRIALES
# INSTITUCIÓN: UNIVERSIDAD TECNOLÓGICA DE QUERÉTARO (UTEQ)
# INGENIERÍA EN TECNOLOGÍAS DE LA INFORMACIÓN E INNOVACIÓN DIGITAL
# ASIGNATURA: FUNDAMENTOS DE INTELIGENCIA ARTIFICIAL
# MODULO: app.py
# ==============================================================================
# RESUMEN DEL ARCHIVO:
# Aplicación principal (Gradio Blocks) del detector de defectos, Etapa 2:
# - Análisis AUTOMÁTICO al cargar la fotografía (sin botón): la CNN clasifica,
#   el motor de reglas asigna prioridad y se llenan todos los campos.
# - Lote e ID de prueba generados automáticamente (editables).
# - Sistema de alertas: banner por prioridad + modo de decisión
#   (automática si la confianza supera el umbral calibrado; si no, pasa a inspector).
# - Contadores de sesión y bitácora de alertas.
# - Foto con el recuadro de la zona donde se detectó el defecto.
# - Diseño responsive (1 columna en celular, 2 en escritorio) y tema claro/oscuro
#   que sigue la configuración del sistema operativo.
# ==============================================================================

import os
# Desactivación de telemetría externa para arranque offline inmediato y seguro
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

import json
import html
from datetime import datetime
from dataclasses import replace
from typing import Tuple, Dict, Any, Optional, List

import numpy as np
import gradio as gr
from PIL import Image, ImageDraw, ImageFont

from core.schemas import (
    DefectCategory,
    ComponentCriticality,
    TriagePriority,
    DefectPrediction,
    TriageResult
)
from core.classifier import BaseDefectClassifier, MockDefectClassifier, build_default_classifier
from core.rules_engine import TriageRuleEngine
from core.sample_generator import generate_samples
from core.storage import InspectionRepository, new_record_id
import ui_content as ui
import ui_tour

# ------------------------------------------------------------------------------
# COMPONENTES DE NEGOCIO
# ------------------------------------------------------------------------------

PROJECT_DIR = os.path.dirname(os.path.abspath(__file__))
SAMPLES_DIR = os.path.join(PROJECT_DIR, "samples")
UPLOADS_DIR = os.environ.get("UPLOADS_DIR") or os.path.join(PROJECT_DIR, "uploads")   # fotos analizadas
GC10_SAMPLES_DIR = os.path.join(SAMPLES_DIR, "gc10")
if not os.path.exists(SAMPLES_DIR) or len(os.listdir(SAMPLES_DIR)) == 0:
    generate_samples(SAMPLES_DIR)

# Fase 2: CNN entrenada (weights/defect_classifier.onnx) si existe; si no, simulador de Fase 1
ACTIVE_CLASSIFIER: BaseDefectClassifier = build_default_classifier()
IS_REAL_MODEL: bool = not isinstance(ACTIVE_CLASSIFIER, MockDefectClassifier)
MODEL_META: Dict[str, Any] = getattr(ACTIVE_CLASSIFIER, "meta", {}) or {}

# El ensamble produce probabilidades "suaves": se usa el umbral calibrado en validación
if IS_REAL_MODEL and getattr(ACTIVE_CLASSIFIER, "confidence_threshold", None):
    TriageRuleEngine.CONFIDENCE_UNCERTAINTY_THRESHOLD = float(ACTIVE_CLASSIFIER.confidence_threshold)

AUTO_THRESHOLD: float = TriageRuleEngine.CONFIDENCE_UNCERTAINTY_THRESHOLD
GLOBAL_ACCURACY: Optional[float] = MODEL_META.get("test_accuracy")
AUTO_ACCURACY: Optional[float] = MODEL_META.get("auto_accuracy")
AUTO_COVERAGE: Optional[float] = MODEL_META.get("auto_coverage")

# Bitácora persistente: Supabase si hay .env configurado; si no, SQLite local (data/inspecciones.db)
REPO = InspectionRepository()
DB_HEADERS = ["Fecha", "Lote", "ID prueba", "Defecto", "Confianza", "Criticidad", "Prioridad", "Decisión", "Defectos"]
PRIORITY_RANK = {TriagePriority.BAJA: 0, TriagePriority.MEDIA: 1, TriagePriority.ALTA: 2, TriagePriority.URGENTE: 3}
PRIORITY_RGB = {TriagePriority.BAJA: (22, 163, 74), TriagePriority.MEDIA: (234, 179, 8),
                TriagePriority.ALTA: (249, 115, 22), TriagePriority.URGENTE: (220, 38, 38)}

HISTORY_HEADERS = ["Hora", "Lote", "ID prueba", "Defecto", "Confianza", "Criticidad", "Prioridad", "Decisión"]
EMPTY_STATS = {"total": 0, "auto": 0, "inspector": 0, "criticas": 0, "conformes": 0}

PRIORITY_STYLE = {
    TriagePriority.BAJA: ("low", "🟢"),
    TriagePriority.MEDIA: ("medium", "🟡"),
    TriagePriority.ALTA: ("high", "🟠"),
    TriagePriority.URGENTE: ("urgent", "🔴"),
}


# ------------------------------------------------------------------------------
# LÓGICA DE ALERTAS Y PRESENTACIÓN
# ------------------------------------------------------------------------------

def _pct(value: Optional[float]) -> str:
    """Formatea una fracción (0-1) como porcentaje legible o '—' si no existe."""
    return f"{value * 100:.1f}%" if value is not None else "—"


def is_automatic_decision(prediction: DefectPrediction) -> bool:
    """La decisión es automática si la confianza alcanza el umbral calibrado."""
    return prediction.confidence >= AUTO_THRESHOLD


def build_alert(prediction: DefectPrediction, triage: TriageResult) -> Dict[str, str]:
    """
    Determina el tipo de alerta a mostrar combinando el modo de decisión
    (automática / inspector) con la prioridad asignada por el motor de reglas.
    """
    conforme = prediction.defect_class == DefectCategory.SUPERFICIE_CONFORME
    if not is_automatic_decision(prediction):
        return {
            "level": "review", "icon": "🔎",
            "title": "Revisión de inspector requerida",
            "text": (f"El modelo no está seguro (confianza {prediction.confidence:.1f}% &lt; {AUTO_THRESHOLD:.0f}%). "
                     "La pieza se aparta para confirmación visual antes de tomar una acción."),
        }
    if triage.priority == TriagePriority.URGENTE:
        return {"level": "urgent", "icon": "🚨", "title": "ALERTA CRÍTICA · Detener la línea",
                "text": "Defecto estructural en componente crítico. Cuarentena del lote y aviso inmediato al supervisor."}
    if triage.priority == TriagePriority.ALTA:
        return {"level": "high", "icon": "⚠️", "title": "Alerta alta · Segregar la pieza",
                "text": "Defecto relevante para la criticidad del componente. Separar y notificar a calidad."}
    if triage.priority == TriagePriority.MEDIA:
        return {"level": "medium", "icon": "🔶", "title": "Atención · Inspección intermedia",
                "text": "Defecto moderado. Derivar a la estación indicada en la recomendación."}
    if conforme:
        return {"level": "ok", "icon": "✅", "title": "Pieza conforme · Liberación automática",
                "text": "No se detectaron defectos. La pieza puede continuar en el flujo de producción."}
    return {"level": "low", "icon": "ℹ️", "title": "Defecto menor · Continuar con registro",
            "text": "Defecto tolerable para esta criticidad. Se registra en la bitácora del lote."}


def render_result_card(prediction: Optional[DefectPrediction], triage: Optional[TriageResult],
                       items: Optional[List[Tuple[DefectPrediction, TriageResult]]] = None,
                       selected: Optional[Tuple[int, int]] = None) -> str:
    """Tarjeta principal de resultado: alerta, defecto, confianza, prioridad y recomendación."""
    if prediction is None or triage is None:
        return """
        <div class="result-card state-idle">
          <div class="alert-banner alert-idle">
            <span class="alert-icon">📷</span>
            <div><div class="alert-title">Esperando fotografía</div>
            <div class="alert-text">Sube o arrastra la foto de la pieza: el análisis se ejecuta automáticamente.</div></div>
          </div>
        </div>"""

    alert = build_alert(prediction, triage)
    pr_class, pr_icon = PRIORITY_STYLE.get(triage.priority, ("medium", "⚪"))
    auto = is_automatic_decision(prediction)
    conf = max(0.0, min(100.0, prediction.confidence))
    decision_chip = (
        f"<span class='chip chip-auto'>🤖 Decisión automática"
        f"{' · exactitud esperada ' + _pct(AUTO_ACCURACY) if AUTO_ACCURACY else ''}</span>"
        if auto else "<span class='chip chip-review'>👷 Enviada a inspector</span>"
    )
    signature_chip = ("<span class='chip chip-sign'>✍️ Requiere firma de supervisor</span>"
                      if triage.requires_human_authorization else "")
    sim_chip = "" if not prediction.is_simulated else "<span class='chip chip-sim'>Modo simulación</span>"
    det_html = ""
    if items and len(items) > 1:
        rows = "".join(
            f"<li><span class='det-num' style='background:rgb{PRIORITY_RGB[t.priority]}'>{i}</span>"
            f"<span class='det-name'>{html.escape(p.defect_class.value)}</span>"
            f"<span class='det-meta'>{p.confidence:.0f}% · {t.priority.value}"
            f"{'' if is_automatic_decision(p) else ' · 👷 inspector'}</span></li>"
            for i, (p, t) in enumerate(items, 1))
        det_html = (f"<div class='dets'><div class='result-label'>{len(items)} defectos detectados en la foto "
                    f"(numerados en la imagen)</div><ol>{rows}</ol></div>")

    return f"""
    <div class="result-card prio-{pr_class}">
      <div class="alert-banner alert-{alert['level']}">
        <span class="alert-icon">{alert['icon']}</span>
        <div><div class="alert-title">{alert['title']}</div>
        <div class="alert-text">{alert['text']}</div></div>
      </div>
      <div class="result-grid">
        <div class="result-main">
          <div class="result-label">{f"Defecto {selected[0]} de {selected[1]} (zona seleccionada)" if selected else "Defecto detectado"}</div>
          <div class="result-defect">{html.escape(prediction.defect_class.value)}</div>
          <div class="conf-row">
            <div class="conf-bar"><div class="conf-fill {'conf-ok' if auto else 'conf-low'}" style="width:{conf:.1f}%"></div>
              <div class="conf-threshold" style="left:{AUTO_THRESHOLD:.0f}%" title="Umbral de decisión automática"></div></div>
            <span class="conf-value">{conf:.1f}%</span>
          </div>
          <div class="result-hint">Confianza del modelo · umbral de decisión automática {AUTO_THRESHOLD:.0f}%</div>
        </div>
        <div class="result-side">
          <div class="result-label">Prioridad</div>
          <div class="prio-pill prio-pill-{pr_class}">{pr_icon} {triage.priority.value.upper()}</div>
          <div class="result-label" style="margin-top:10px">Criticidad</div>
          <div class="result-crit">{triage.criticality.value}</div>
        </div>
      </div>
      <div class="chips">{decision_chip}{signature_chip}{sim_chip}</div>
      {det_html}
      <div class="reco">
        <div class="result-label">Recomendación operativa</div>
        <p>{html.escape(triage.recommendation)}</p>
      </div>
      <div class="trace">Lote <b>{html.escape(triage.lot_id)}</b> · ID <b>{html.escape(triage.test_id)}</b> ·
        {datetime.fromisoformat(triage.timestamp).strftime('%H:%M:%S')}</div>
    </div>"""


def render_stats(stats: Dict[str, int]) -> str:
    """Contadores de la sesión de inspección (alimentan el sistema de alertas)."""
    total = stats.get("total", 0)
    auto_pct = f"{stats['auto'] / total * 100:.0f}%" if total else "—"
    insp_pct = f"{stats['inspector'] / total * 100:.0f}%" if total else "—"
    return f"""
    <div class="kpi-grid">
      <div class="kpi"><div class="kpi-value">{total}</div><div class="kpi-label">Piezas analizadas</div></div>
      <div class="kpi kpi-auto"><div class="kpi-value">{stats['auto']}</div><div class="kpi-label">Decisión automática · {auto_pct}</div></div>
      <div class="kpi kpi-review"><div class="kpi-value">{stats['inspector']}</div><div class="kpi-label">A inspector · {insp_pct}</div></div>
      <div class="kpi kpi-urgent"><div class="kpi-value">{stats['criticas']}</div><div class="kpi-label">Alertas altas / críticas</div></div>
      <div class="kpi kpi-ok"><div class="kpi-value">{stats['conformes']}</div><div class="kpi-label">Piezas conformes</div></div>
    </div>"""


def render_header() -> str:
    """Encabezado con la ficha del modelo activo y sus métricas de desempeño."""
    if IS_REAL_MODEL:
        model_txt = "Ensamble de 3 redes neuronales + explicabilidad CAM"
        metrics = (f"<span class='metric'><b>{_pct(GLOBAL_ACCURACY)}</b> exactitud global</span>"
                   f"<span class='metric'><b>{_pct(AUTO_ACCURACY)}</b> en decisiones automáticas</span>"
                   f"<span class='metric'><b>{_pct(1 - AUTO_COVERAGE) if AUTO_COVERAGE else '—'}</b> de casos a inspector</span>")
    else:
        model_txt = "Modo demostración (no se encontró weights/defect_classifier.onnx)"
        metrics = "<span class='metric'>Modo demostración</span>"
    return ui.brand_bar(model_txt, metrics)


def _colormap(v: np.ndarray) -> np.ndarray:
    """Mapa de color tipo 'jet' (azul → cian → amarillo → rojo) sin depender de matplotlib."""
    stops = np.array([0.0, 0.35, 0.65, 1.0])
    colors = np.array([[0, 0, 160], [0, 200, 255], [255, 230, 0], [230, 0, 0]], dtype=np.float32)
    return np.stack([np.interp(v, stops, colors[:, c]) for c in range(3)], axis=-1)


def _font(size: int):
    """Fuente con acentos: Arial (Windows), DejaVu (Linux) o la de Pillow como último recurso."""
    for name in ("arial.ttf", "segoeui.ttf", "DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:
            continue
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def render_overlay(image: Image.Image, full: DefectPrediction, items: List[Tuple[DefectPrediction, TriageResult]],
                   show_heatmap: bool = True, only: Optional[int] = None) -> Image.Image:
    """
    Dibuja sobre la foto: el mapa de calor (dónde se fijó la red) y un recuadro numerado
    por cada defecto, con el color de su prioridad.
    """
    img = image.convert("RGB")
    W, H = img.size
    if show_heatmap and full.heatmap is not None and full.heatmap.shape == (H, W) and full.heatmap.max() > 0:
        heat = full.heatmap.astype(np.float32)
        if only is not None and items[only][0].region:      # solo el mapa de calor de la zona elegida
            x0, y0, x1, y1 = items[only][0].region
            mask = np.zeros_like(heat); mask[y0:y1, x0:x1] = 1.0
            heat = heat * mask
        alpha = (np.clip(heat, 0, 1) ** 1.5 * 0.6)[..., None]
        base = np.asarray(img, dtype=np.float32)
        img = Image.fromarray((base * (1 - alpha) + _colormap(heat) * alpha).astype(np.uint8))
    draw = ImageDraw.Draw(img)
    width = max(3, int(min(W, H) * 0.008))
    font = _font(max(14, int(min(W, H) * 0.045)))
    placed: List[Tuple[int, int, int, int]] = []          # etiquetas ya dibujadas (para no encimarlas)
    for i, (pred, tri) in enumerate(items, 1):
        if only is not None and i - 1 != only:
            continue
        if pred.defect_class == DefectCategory.SUPERFICIE_CONFORME or not pred.region:
            continue
        x0, y0, x1, y1 = pred.region
        if (x0, y0, x1, y1) == (0, 0, W, H) and len(items) == 1 and only is None:
            continue                  # la foto completa es la zona: no hace falta recuadro
        color = PRIORITY_RGB.get(tri.priority, (239, 68, 68))
        draw.rectangle([x0, y0, x1 - 1, y1 - 1], outline=color, width=width)
        label = f" {i} {pred.defect_class.value} {pred.confidence:.0f}% "
        tb = draw.textbbox((0, 0), label, font=font)
        tw, th = tb[2] - tb[0], tb[3] - tb[1]
        ty = y0 - th - 8 if y0 - th - 8 > 0 else y0 + width
        tx = min(x0, max(0, W - tw - 4))
        rect = (tx, ty, tx + tw + 4, ty + th + 8)
        while any(not (rect[2] <= p[0] or rect[0] >= p[2] or rect[3] <= p[1] or rect[1] >= p[3]) for p in placed):
            ty = rect[3] + 2                                   # se baja hasta no encimarse
            rect = (tx, ty, tx + tw + 4, ty + th + 8)
        placed.append(rect)
        draw.rectangle(list(rect), fill=color)
        draw.text((tx + 2, ty + 2), label, fill=(255, 255, 255), font=font)
    return img


def evaluate_all(full: DefectPrediction, criticality: ComponentCriticality, lot: str, test_id: str):
    """
    Evalúa en el motor de reglas cada defecto encontrado y elige como resultado principal
    el más grave (mayor prioridad; a igual prioridad, mayor confianza).
    """
    preds = [replace(full, defect_class=d["defect"], confidence=d["confidence"], region=d["region"],
                     raw_probabilities=d.get("probabilities") or full.raw_probabilities)
             for d in (full.detections or [])] or [full]
    items = [(p, TriageRuleEngine.evaluate(p, criticality, lot_id=lot, test_id=test_id)) for p in preds]
    items.sort(key=lambda it: (PRIORITY_RANK[it[1].priority], it[0].confidence), reverse=True)
    return items[0][0], items[0][1], items


def save_test_images(rec_id: str, test_id: str, image: Image.Image, overlay: Optional[Image.Image],
                     names: Optional[Tuple[str, str]] = None) -> Tuple[Optional[str], Optional[str]]:
    """
    Guarda en uploads/ la foto original y la foto con el resultado (recuadros + mapa de calor).
    Devuelve sus rutas relativas al proyecto (p. ej. 'uploads/20261206_221530_TST-00001_ab12cd34.png'),
    que son las que se registran en la base de datos.
    """
    os.makedirs(UPLOADS_DIR, exist_ok=True)
    if names is None:
        safe_id = "".join(ch for ch in test_id if ch.isalnum() or ch in "-_") or "TST"
        base = f"{datetime.now():%Y%m%d_%H%M%S}_{safe_id}_{rec_id[:8]}"
        names = (f"{base}.png", f"{base}_resultado.png")
    paths = []
    for img, name in ((image, names[0]), (overlay, names[1])):
        if img is None:
            paths.append(None)
            continue
        if img.mode not in ("L", "RGB"):
            img = img.convert("RGB")
        img.save(os.path.join(UPLOADS_DIR, name), format="PNG")
        paths.append(f"uploads/{name}")
    return paths[0], paths[1]


def _record(rec_id: str, full: DefectPrediction, pred: DefectPrediction, triage: TriageResult,
            items: List[Tuple[DefectPrediction, TriageResult]],
            images: Tuple[Optional[str], Optional[str]] = (None, None)) -> Dict[str, Any]:
    """Registro de la bitácora que se guarda en Supabase / SQLite."""
    return {
        "id": rec_id, "created_at": datetime.now().astimezone().isoformat(),
        "lote": triage.lot_id, "test_id": triage.test_id, "defecto": pred.defect_class.value,
        "confianza": round(pred.confidence, 2), "criticidad": triage.criticality.value,
        "prioridad": triage.priority.value,
        "decision": "automatica" if is_automatic_decision(pred) else "inspector",
        "requiere_firma": bool(triage.requires_human_authorization), "num_defectos": len(full.detections or []),
        "detecciones": [{"defecto": p.defect_class.value, "confianza": round(p.confidence, 2),
                         "prioridad": t.priority.value, "region": list(p.region) if p.region else None}
                        for p, t in items],
        "recomendacion": triage.recommendation, "modelo": full.model_name,
        "imagen_url": images[0], "imagen_resultado_url": images[1],
    }


def _local_time(value: Any) -> str:
    """Convierte la fecha guardada (UTC en Supabase) a la hora local de este equipo."""
    text = str(value or "")
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00")).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        return text[:19].replace("T", " ")


def load_db_history(limit: int = 100, with_ids: bool = False):
    """Últimos registros guardados en la base de datos, para la pestaña de historial."""
    try:
        rows = REPO.recent(limit)
    except Exception as exc:
        err = [[f"Error al leer la base de datos: {exc}"] + [""] * (len(DB_HEADERS) - 1)]
        return (err, []) if with_ids else err
    out = []
    for r in rows:
        fecha = _local_time(r.get("created_at"))
        decision = "🤖 Automática" if r.get("decision") == "automatica" else "👷 Inspector"
        conf = r.get("confianza")
        out.append([fecha, r.get("lote"), r.get("test_id"), r.get("defecto"),
                    f"{conf:.1f}%" if isinstance(conf, (int, float)) else conf,
                    r.get("criticidad"), r.get("prioridad"), decision, r.get("num_defectos")])
    return (out, [r.get("id") for r in rows]) if with_ids else out


def storage_status() -> str:
    msg = f"💾 Guardando en <b>{REPO.backend_name}</b>"
    if REPO.last_error:
        msg += f" · <span style='color:var(--urgent)'>aviso: {html.escape(REPO.last_error[:160])}</span>"
    return f"<div class='storage-status'>{msg}</div>"


def probabilities_for_label(prediction: DefectPrediction) -> Dict[str, float]:
    """Convierte las probabilidades (0-100) al formato de gr.Label (0-1)."""
    return {k: v / 100.0 for k, v in prediction.raw_probabilities.items()}


def build_audit(prediction: DefectPrediction, triage: TriageResult) -> str:
    """JSON de trazabilidad de la decisión."""
    payload = {
        "auditoria_calidad": triage.to_dict(),
        "decision": "automatica" if is_automatic_decision(prediction) else "revision_inspector",
        "umbral_decision_automatica": f"{AUTO_THRESHOLD:.0f}%",
        "distribucion_probabilidades": prediction.to_dict()["raw_probabilities"],
        "modo_operativo": (f"Inferencia CNN real: {prediction.model_name}" if not prediction.is_simulated
                           else "Simulación Calibrada (Fase 1 UTEQ)"),
        "region_analizada_xyxy": list(prediction.region) if prediction.region else None,
        "defectos_detectados": prediction.to_dict().get("detections", []),
    }
    return json.dumps(payload, indent=2, ensure_ascii=False)


def _history_row(prediction: DefectPrediction, triage: TriageResult) -> List[str]:
    return [
        datetime.fromisoformat(triage.timestamp).strftime("%H:%M:%S"),
        triage.lot_id, triage.test_id, prediction.defect_class.value,
        f"{prediction.confidence:.1f}%", triage.criticality.value, triage.priority.value,
        "🤖 Automática" if is_automatic_decision(prediction) else "👷 Inspector",
    ]


def _update_stats(stats: Dict[str, int], prediction: DefectPrediction, triage: TriageResult, sign: int) -> Dict[str, int]:
    """Suma (sign=+1) o resta (sign=-1) una decisión a los contadores."""
    s = dict(stats)
    s["total"] += sign
    if is_automatic_decision(prediction):
        s["auto"] += sign
    else:
        s["inspector"] += sign
    if triage.priority in (TriagePriority.ALTA, TriagePriority.URGENTE):
        s["criticas"] += sign
    if prediction.defect_class == DefectCategory.SUPERFICIE_CONFORME:
        s["conformes"] += sign
    return s


def _parse_criticality(value: str) -> ComponentCriticality:
    try:
        return ComponentCriticality(value)
    except ValueError:
        return ComponentCriticality.MEDIA


def _next_ids(lot: str, counter: int) -> Tuple[str, str, int]:
    """Genera lote (si está vacío) e ID de prueba consecutivo para la nueva pieza."""
    counter += 1
    lot = (lot or "").strip() or f"LOT-{datetime.now():%Y%m%d}"
    return lot, f"TST-{counter:05d}", counter


# ------------------------------------------------------------------------------
# CONTROLADORES DE EVENTOS
# ------------------------------------------------------------------------------

def _selector_updates(items) -> tuple:
    """Actualiza el selector de defectos (visible solo si hay más de uno) y oculta el acercamiento."""
    return (gr.update(choices=detection_choices(items) if items else [ALL_LABEL], value=ALL_LABEL,
                      visible=bool(items) and len(items) > 1),
            gr.update(value=None, visible=False))


def on_image_change(image, lot, criticality, history, stats, counter, show_heatmap=True):
    """
    Se ejecuta automáticamente al cargar o cambiar la fotografía:
    genera IDs, clasifica, evalúa reglas para cada defecto, actualiza alertas,
    contadores y bitácora, y guarda el registro en la base de datos.
    """
    history = list(history or [])
    stats = dict(stats or EMPTY_STATS)
    if image is None:
        return (gr.update(), gr.update(), None, None, render_result_card(None, None), None, "{}",
                render_stats(stats), history, history, stats, counter) + _selector_updates(None)

    lot, test_id, counter = _next_ids(lot, counter or 0)
    try:
        full = ACTIVE_CLASSIFIER.predict(image)
    except Exception as exc:  # error de inferencia: se informa en la tarjeta
        card = f"""<div class="result-card"><div class="alert-banner alert-urgent"><span class="alert-icon">❌</span>
                <div><div class="alert-title">Error al procesar la imagen</div>
                <div class="alert-text">{html.escape(str(exc))}</div></div></div></div>"""
        return (lot, test_id, None, None, card, None, "{}", render_stats(stats), history, history, stats,
                counter) + _selector_updates(None)

    prediction, triage, items = evaluate_all(full, _parse_criticality(criticality), lot, test_id)
    stats = _update_stats(stats, prediction, triage, +1)
    history = [_history_row(prediction, triage)] + history
    rec_id = new_record_id()
    overlay = render_overlay(image, full, items, show_heatmap)
    images: Tuple[Optional[str], Optional[str]] = (None, None)
    try:
        images = save_test_images(rec_id, test_id, image, render_overlay(image, full, items, True))
    except Exception as exc:
        REPO.last_error = f"No se pudo guardar la imagen en uploads/: {exc}"
    try:
        REPO.save(_record(rec_id, full, prediction, triage, items, images))
    except Exception as exc:
        REPO.last_error = str(exc)
    current = {"image": image, "full": full, "prediction": prediction, "triage": triage, "items": items,
               "rec_id": rec_id, "images": images}
    return (lot, test_id, current, overlay,
            render_result_card(prediction, triage, items), probabilities_for_label(prediction),
            build_audit(full if full.detections else prediction, triage),
            render_stats(stats), history, history, stats, counter) + _selector_updates(items)


def on_criticality_change(criticality, lot, test_id, current, history, stats, show_heatmap=True):
    """Recalcula la prioridad al instante cuando el operador cambia la criticidad (sin re-clasificar)."""
    if not current:
        return gr.update(), gr.update(), gr.update(), gr.update(), history, stats, current, gr.update()
    full, old_pred, old = current["full"], current["prediction"], current["triage"]
    prediction, triage, items = evaluate_all(full, _parse_criticality(criticality),
                                             lot or old.lot_id, test_id or old.test_id)
    stats = _update_stats(_update_stats(stats, old_pred, old, -1), prediction, triage, +1)
    history = list(history or [])
    if history:
        history[0] = _history_row(prediction, triage)
    rec = _record(current["rec_id"], full, prediction, triage, items, current.get("images", (None, None)))
    try:
        if current.get("images") and current["images"][0]:       # los colores de prioridad cambiaron
            save_test_images(current["rec_id"], triage.test_id, current["image"],
                             render_overlay(current["image"], full, items, True),
                             names=tuple(os.path.basename(p) for p in current["images"]))
    except Exception as exc:
        REPO.last_error = f"No se pudo actualizar la imagen de resultado: {exc}"
    try:
        REPO.update(current["rec_id"], {k: rec[k] for k in ("defecto", "confianza", "criticidad", "prioridad",
                                                             "decision", "requiere_firma", "detecciones",
                                                             "recomendacion")})
    except Exception as exc:
        REPO.last_error = str(exc)
    current = dict(current, prediction=prediction, triage=triage, items=items)
    return (render_result_card(prediction, triage, items), build_audit(full if full.detections else prediction, triage),
            render_stats(stats), history, history, stats, current,
            render_overlay(current["image"], full, items, show_heatmap))


ALL_LABEL = "Todos los defectos"


def detection_choices(items: List[Tuple[DefectPrediction, TriageResult]]) -> List[str]:
    """Opciones del selector: 'Todos' + un botón por defecto numerado."""
    return [ALL_LABEL] + [f"{i}. {p.defect_class.value} · {p.confidence:.0f}%" for i, (p, _) in enumerate(items, 1)]


def _selected_index(choice: Optional[str]) -> Optional[int]:
    if not choice or choice == ALL_LABEL:
        return None
    try:
        return int(choice.split(".", 1)[0]) - 1
    except ValueError:
        return None


def zoom_crop(image: Image.Image, pred: DefectPrediction) -> Optional[Image.Image]:
    """Acercamiento de la zona del defecto seleccionado (con un pequeño margen)."""
    if not pred.region:
        return None
    W, H = image.size
    x0, y0, x1, y1 = pred.region
    m = int(0.08 * max(x1 - x0, y1 - y0))
    return image.convert("RGB").crop((max(0, x0 - m), max(0, y0 - m), min(W, x1 + m), min(H, y1 + m)))


def on_select_detection(choice, show_heatmap, current):
    """
    Muestra solo el defecto elegido: recuadro, mapa de calor de su zona, acercamiento,
    su tarjeta de resultado (clase, confianza, prioridad, recomendación) y sus probabilidades.
    """
    if not current:
        return gr.update(), gr.update(), gr.update(), gr.update(visible=False)
    items = current["items"]
    idx = _selected_index(choice)
    if idx is None or idx >= len(items):
        return (render_overlay(current["image"], current["full"], items, show_heatmap),
                render_result_card(current["prediction"], current["triage"], items),
                probabilities_for_label(current["prediction"]), gr.update(value=None, visible=False))
    pred, tri = items[idx]
    return (render_overlay(current["image"], current["full"], items, show_heatmap, only=idx),
            render_result_card(pred, tri, None, selected=(idx + 1, len(items))),
            probabilities_for_label(pred), gr.update(value=zoom_crop(current["image"], pred), visible=True))


def on_image_click(current, evt: gr.SelectData):
    """Al hacer clic sobre la imagen se elige el recuadro (el más pequeño) que contiene ese punto."""
    if not current or evt is None or evt.index is None:
        return gr.update()
    x, y = evt.index[0], evt.index[1]
    hits = [(i, (p.region[2] - p.region[0]) * (p.region[3] - p.region[1]))
            for i, (p, _) in enumerate(current["items"])
            if p.region and p.region[0] <= x < p.region[2] and p.region[1] <= y < p.region[3]]
    if not hits:
        return gr.update(value=ALL_LABEL)
    return gr.update(value=detection_choices(current["items"])[min(hits, key=lambda h: h[1])[0] + 1])


def on_toggle_heatmap(show_heatmap, choice, current):
    """Muestra u oculta el mapa de calor sin volver a analizar."""
    if not current:
        return gr.update()
    return render_overlay(current["image"], current["full"], current["items"], show_heatmap,
                          only=_selected_index(choice))


def on_refresh_db():
    rows, ids = load_db_history(with_ids=True)
    return rows, storage_status(), ids


def _open_saved_image(rel_path: Optional[str]) -> Optional[Image.Image]:
    if not rel_path:
        return None
    path = os.path.join(UPLOADS_DIR, os.path.basename(rel_path))
    if not os.path.exists(path):
        return None
    with Image.open(path) as im:
        return im.copy()


def render_saved_card(rec: Dict[str, Any]) -> str:
    """Tarjeta con los resultados de una prueba guardada."""
    try:
        prio = TriagePriority(rec.get("prioridad"))
    except ValueError:
        prio = TriagePriority.MEDIA
    pr_class, pr_icon = PRIORITY_STYLE.get(prio, ("medium", "⚪"))
    conf = rec.get("confianza") or 0
    auto = rec.get("decision") == "automatica"
    dets = rec.get("detecciones") or []
    if isinstance(dets, str):
        try:
            dets = json.loads(dets)
        except ValueError:
            dets = []
    det_rows = "".join(
        f"<li><span class='det-num' style='background:rgb{PRIORITY_RGB.get(TriagePriority(d.get('prioridad', 'Media')), (100, 100, 100))}'>{i}</span>"
        f"<span class='det-name'>{html.escape(str(d.get('defecto')))}</span>"
        f"<span class='det-meta'>{float(d.get('confianza', 0)):.0f}% · {html.escape(str(d.get('prioridad')))}</span></li>"
        for i, d in enumerate(dets, 1))
    fecha = _local_time(rec.get("created_at"))
    missing = "" if _open_saved_image(rec.get("imagen_url")) else (
        "<div class='chips'><span class='chip chip-sign'>⚠️ La foto de esta prueba no está en uploads/ "
        "de este equipo</span></div>")
    return f"""
    <div class="result-card prio-{pr_class}">
      <div class="result-grid">
        <div class="result-main">
          <div class="result-label">Prueba guardada · {html.escape(fecha)}</div>
          <div class="result-defect">{html.escape(str(rec.get('defecto')))}</div>
          <div class="result-hint">Confianza {conf:.1f}% · {'🤖 Decisión automática' if auto else '👷 Enviada a inspector'}
            {' · ✍️ requiere firma' if rec.get('requiere_firma') else ''}</div>
        </div>
        <div class="result-side">
          <div class="result-label">Prioridad</div>
          <div class="prio-pill prio-pill-{pr_class}">{pr_icon} {html.escape(str(rec.get('prioridad', '')).upper())}</div>
          <div class="result-label" style="margin-top:10px">Criticidad</div>
          <div class="result-crit">{html.escape(str(rec.get('criticidad')))}</div>
        </div>
      </div>
      {missing}
      {f"<div class='dets'><div class='result-label'>Defectos detectados</div><ol>{det_rows}</ol></div>" if det_rows else ""}
      <div class="reco"><div class="result-label">Recomendación operativa</div>
        <p>{html.escape(str(rec.get('recomendacion') or ''))}</p></div>
      <div class="trace">Lote <b>{html.escape(str(rec.get('lote')))}</b> · ID <b>{html.escape(str(rec.get('test_id')))}</b>
        · Imagen: <code>{html.escape(str(rec.get('imagen_url') or '—'))}</code></div>
    </div>"""


def on_db_select(ids, evt: gr.SelectData):
    """Al hacer clic en una fila del historial se muestran los resultados y las fotos de esa prueba."""
    if not ids or evt is None or evt.index is None:
        return gr.update(), gr.update(), gr.update()
    row = evt.index[0] if isinstance(evt.index, (list, tuple)) else evt.index
    if row is None or row >= len(ids):
        return gr.update(), gr.update(), gr.update()
    rec = REPO.get(ids[row])
    if not rec:
        return "<div class='storage-status'>No se encontró el registro.</div>", None, None
    original = _open_saved_image(rec.get("imagen_url"))
    result = _open_saved_image(rec.get("imagen_resultado_url"))
    return render_saved_card(rec), result, original


def on_export_csv():
    """Exporta la bitácora guardada a CSV (abre en Excel)."""
    return REPO.export_csv()


def on_reset_form():
    """Botón "Nueva pieza": limpia la foto y los resultados (contadores y bitácora se conservan)."""
    return (None, "", None, None, render_result_card(None, None), None, "{}") + _selector_updates(None)


def on_try_example(counter_ex):
    """Carga una foto de ejemplo distinta cada vez (para demostraciones sin fotos propias)."""
    files = [f[0] for f in _build_sample_files()]
    if not files:
        return gr.update(), counter_ex
    preferred = [f for f in files if "foto_completa" in os.path.basename(f)] + \
                [f for f in files if "foto_completa" not in os.path.basename(f)]
    path = preferred[(counter_ex or 0) % len(preferred)]
    with Image.open(path) as im:
        return im.copy(), (counter_ex or 0) + 1


def on_clear_session():
    """Reinicia contadores y bitácora de la sesión."""
    return render_stats(EMPTY_STATS), [], [], dict(EMPTY_STATS), 0


# ------------------------------------------------------------------------------
# ESTILOS (claro / oscuro automático según el sistema)
# ------------------------------------------------------------------------------

CUSTOM_CSS = """
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
/* Evita desbordes horizontales: nada puede forzar un ancho mayor que la pantalla */
.gradio-container, .gradio-container .main, .gradio-container main.contain, .gradio-container .wrap { min-width: 0 !important; }
.main-row { flex-wrap: wrap !important; gap: 16px !important; }
.main-row > .column { flex: 1 1 360px !important; min-width: min(100%, 340px) !important; }
@media (max-width: 860px) { .main-row > .column { flex: 1 1 100% !important; } }
/* La tabla de bitácora no debe ensanchar la página: se desplaza dentro de su propio cuadro */
.history-table { max-width: min(1240px, calc(100vw - 72px)) !important; }
.history-table .table-container { max-width: min(1220px, calc(100vw - 88px)) !important; overflow-x: auto !important; }
.examples-gc10 table, .examples-gc10 .gallery { max-width: 100%; }
:root {
  --ok: #16a34a; --low: #16a34a; --medium: #ca8a04; --high: #ea580c; --urgent: #dc2626; --review: #7c3aed; --info: #2563eb;
}
.dark { --ok: #22c55e; --low: #22c55e; --medium: #facc15; --high: #fb923c; --urgent: #f87171; --review: #a78bfa; --info: #60a5fa; }

/* Encabezado */
.app-header { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between;
  padding: 18px 20px; border-radius: 16px; border: 1px solid var(--border-color-primary);
  background: linear-gradient(135deg, color-mix(in srgb, var(--info) 12%, transparent), transparent 60%), var(--block-background-fill); }
.brand { display: flex; gap: 14px; align-items: center; }
.brand-mark { font-size: 30px; width: 52px; height: 52px; display: grid; place-items: center; border-radius: 14px;
  background: color-mix(in srgb, var(--info) 15%, transparent); }
.app-header h1 { margin: 0; font-size: clamp(1.15rem, 2.4vw, 1.6rem); font-weight: 700; line-height: 1.2; }
.app-header p { margin: 4px 0 0; opacity: .7; font-size: .9rem; }
.model-card { padding: 10px 14px; border-radius: 12px; background: var(--background-fill-secondary); max-width: 100%; }
.model-name { font-weight: 600; font-size: .9rem; margin-bottom: 6px; }
.metrics { display: flex; flex-wrap: wrap; gap: 6px 14px; font-size: .82rem; opacity: .9; }
.metric b { color: var(--info); }

/* KPIs */
.kpi-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr)); gap: 10px; }
.kpi { padding: 12px 14px; border-radius: 12px; border: 1px solid var(--border-color-primary); background: var(--block-background-fill);
  border-top: 4px solid var(--info); }
.kpi-value { font-size: 1.6rem; font-weight: 700; line-height: 1.1; }
.kpi-label { font-size: .8rem; opacity: .75; margin-top: 2px; }
.kpi-auto { border-top-color: var(--info); } .kpi-review { border-top-color: var(--review); }
.kpi-urgent { border-top-color: var(--urgent); } .kpi-ok { border-top-color: var(--ok); }

/* Tarjeta de resultado */
.result-card { border-radius: 16px; border: 1px solid var(--border-color-primary); background: var(--block-background-fill);
  overflow: hidden; border-left: 8px solid var(--border-color-primary); }
.result-card.prio-low { border-left-color: var(--low); } .result-card.prio-medium { border-left-color: var(--medium); }
.result-card.prio-high { border-left-color: var(--high); } .result-card.prio-urgent { border-left-color: var(--urgent); }
.alert-banner { display: flex; gap: 12px; align-items: flex-start; padding: 14px 18px; }
.alert-icon { font-size: 1.6rem; line-height: 1; }
.alert-title { font-weight: 700; font-size: 1.05rem; }
.alert-text { font-size: .9rem; opacity: .85; margin-top: 2px; }
.alert-idle { background: var(--background-fill-secondary); }
.alert-ok { background: color-mix(in srgb, var(--ok) 16%, transparent); }
.alert-low { background: color-mix(in srgb, var(--low) 12%, transparent); }
.alert-medium { background: color-mix(in srgb, var(--medium) 18%, transparent); }
.alert-high { background: color-mix(in srgb, var(--high) 18%, transparent); }
.alert-urgent { background: color-mix(in srgb, var(--urgent) 20%, transparent); animation: pulse 1.6s ease-in-out infinite; }
.alert-review { background: color-mix(in srgb, var(--review) 18%, transparent); }
@keyframes pulse { 50% { background: color-mix(in srgb, var(--urgent) 32%, transparent); } }
@media (prefers-reduced-motion: reduce) { .alert-urgent { animation: none; } }

.result-grid { display: grid; grid-template-columns: 1fr auto; gap: 16px; padding: 16px 18px 6px; }
@media (max-width: 560px) { .result-grid { grid-template-columns: 1fr; } }
.result-label { font-size: .75rem; text-transform: uppercase; letter-spacing: .06em; opacity: .65; }
.result-defect { font-size: clamp(1.4rem, 3.2vw, 2rem); font-weight: 800; line-height: 1.15; margin: 2px 0 10px; }
.conf-row { display: flex; align-items: center; gap: 10px; }
.conf-bar { position: relative; flex: 1; height: 12px; border-radius: 99px; background: var(--background-fill-secondary); overflow: visible; }
.conf-fill { height: 100%; border-radius: 99px; transition: width .4s ease; }
.conf-ok { background: var(--info); } .conf-low { background: var(--review); }
.conf-threshold { position: absolute; top: -4px; bottom: -4px; width: 2px; background: var(--body-text-color); opacity: .55; }
.conf-value { font-weight: 700; min-width: 56px; text-align: right; }
.result-hint { font-size: .75rem; opacity: .6; margin-top: 4px; }
.prio-pill { display: inline-block; margin-top: 4px; padding: 8px 14px; border-radius: 99px; font-weight: 800; font-size: 1rem; }
.prio-pill-low { background: color-mix(in srgb, var(--low) 20%, transparent); }
.prio-pill-medium { background: color-mix(in srgb, var(--medium) 25%, transparent); }
.prio-pill-high { background: color-mix(in srgb, var(--high) 25%, transparent); }
.prio-pill-urgent { background: var(--urgent); color: #fff; }
.result-crit { font-weight: 600; margin-top: 2px; }
.chips { display: flex; flex-wrap: wrap; gap: 8px; padding: 6px 18px; }
.chip { font-size: .8rem; padding: 4px 10px; border-radius: 99px; border: 1px solid var(--border-color-primary); }
.chip-auto { border-color: var(--info); } .chip-review { border-color: var(--review); background: color-mix(in srgb, var(--review) 12%, transparent); }
.chip-sign { border-color: var(--high); } .chip-sim { opacity: .7; }
.reco { padding: 6px 18px 4px; } .reco p { margin: 4px 0 0; line-height: 1.45; }
.trace { padding: 8px 18px 14px; font-size: .8rem; opacity: .65; }

.dets { padding: 4px 18px 2px; }
.dets ol { list-style: none; margin: 6px 0 0; padding: 0; display: grid; gap: 6px; }
.dets li { display: flex; align-items: center; gap: 10px; padding: 6px 10px; border-radius: 10px; background: var(--background-fill-secondary); }
.det-num { min-width: 24px; height: 24px; border-radius: 99px; display: grid; place-items: center; color: #fff; font-weight: 700; font-size: .8rem; }
.det-name { font-weight: 600; flex: 1; }
.det-meta { font-size: .85rem; opacity: .8; }
.storage-status { font-size: .85rem; opacity: .85; padding: 4px 2px; }
.section-title { font-weight: 700; font-size: 1rem; margin: 2px 0; }
.footer-text { text-align: center; font-size: .78rem; opacity: .6; padding: 10px 0 4px; line-height: 1.5; }
"""


def get_theme() -> gr.Theme:
    """Tema base neutro: Gradio aplica automáticamente el modo claro u oscuro del sistema."""
    return gr.themes.Soft(
        primary_hue="blue",
        neutral_hue="slate",
        radius_size="lg",
        font=["Inter", "Segoe UI", "system-ui", "sans-serif"],
    )


def _build_sample_files() -> list:
    """Galería: imágenes reales de GC10-DET (samples/gc10) o, si no existen, las sintéticas."""
    if os.path.isdir(GC10_SAMPLES_DIR):
        files = sorted(f for f in os.listdir(GC10_SAMPLES_DIR) if f.lower().endswith((".png", ".jpg", ".jpeg")))
        if files:
            return [[os.path.join(GC10_SAMPLES_DIR, f)] for f in files]
    return [[os.path.join(SAMPLES_DIR, f)] for f in sorted(os.listdir(SAMPLES_DIR)) if f.lower().endswith(".png")]


# ------------------------------------------------------------------------------
# CONSTRUCCIÓN DE LA INTERFAZ
# ------------------------------------------------------------------------------

def build_app() -> gr.Blocks:
    """Construye la interfaz: 1 columna en celular, 2 columnas en escritorio."""
    with gr.Blocks(title=f"{ui.PRODUCT_NAME} · {ui.TAGLINE}") as demo:
        current_state = gr.State(None)
        history_state = gr.State([])
        stats_state = gr.State(dict(EMPTY_STATS))
        counter_state = gr.State(0)
        example_state = gr.State(0)

        gr.HTML(render_header(), elem_classes=["bare"])

        with gr.Tabs(selected="inicio", elem_classes=["main-tabs"]) as main_tabs:
            # ================= INICIO =================
            with gr.Tab("🏠 Inicio", id="inicio"):
                hero, rest = ui.landing_html(_pct(GLOBAL_ACCURACY), _pct(AUTO_ACCURACY),
                                             _pct(1 - AUTO_COVERAGE) if AUTO_COVERAGE else "—").split("<!--SPLIT-->")
                gr.HTML(hero, elem_classes=["bare"])
                with gr.Row(elem_classes=["cta-row"]):
                    btn_start = gr.Button("🚀 Probar ahora", variant="primary", size="lg")
                    btn_guide = gr.Button("📘 Ver cómo se usa", variant="secondary", size="lg")
                gr.HTML(rest, elem_classes=["bare"])
                btn_start3 = gr.Button("🚀 Empezar a inspeccionar", variant="primary", size="lg")

            # ================= INSPECCIÓN =================
            with gr.Tab("🔍 Inspección", id="inspeccion") as tab_inspeccion:
                gr.HTML(ui.onboarding_html(), elem_classes=["bare"])
                with gr.Row(elem_classes=["tour-row"]):
                    btn_tour = gr.Button("🧭 Ver tutorial", variant="secondary", size="sm", scale=0, min_width=150)
                stats_html = gr.HTML(render_stats(EMPTY_STATS), elem_classes=["bare"], elem_id="vg-stats")
                with gr.Row(equal_height=False, elem_classes=["main-row"]):
                    # ---------------- Columna izquierda: pieza ----------------
                    with gr.Column(scale=5, min_width=320):
                        gr.HTML("<div class='section-title'>📥 Pieza a inspeccionar</div>", elem_classes=["bare"])
                        image_input = gr.Image(label="Fotografía de la pieza (se analiza al cargarla)", type="pil",
                                               sources=["upload", "clipboard", "webcam"], height=300,
                                               elem_id="vg-image")
                        btn_example = gr.Button("✨ Probar con un ejemplo", variant="primary", elem_id="vg-example")
                        criticality_input = gr.Radio(choices=["Baja", "Media", "Crítica"], value="Media",
                                                     label="Criticidad del componente",
                                                     info="Si la cambias, la prioridad se recalcula al instante.",
                                                     elem_id="vg-crit")
                        with gr.Row(elem_id="vg-ids"):
                            lot_input = gr.Textbox(label="Lote", placeholder="Se genera automáticamente", min_width=140)
                            test_id_input = gr.Textbox(label="ID de prueba", placeholder="Automático",
                                                       interactive=False, min_width=140)
                        with gr.Row(elem_id="vg-actions"):
                            btn_reset = gr.Button("🔄 Nueva pieza", variant="secondary")
                            btn_clear = gr.Button("🧹 Reiniciar sesión", variant="secondary")
                        with gr.Column(elem_id="vg-gallery"):
                            gr.Examples(examples=_build_sample_files(), inputs=[image_input],
                                        label="Galería de ejemplos (GC10-DET) · haz clic para analizar",
                                        examples_per_page=16)

                    # ---------------- Columna derecha: resultado ----------------
                    with gr.Column(scale=6, min_width=320):
                        result_html = gr.HTML(render_result_card(None, None), elem_classes=["bare"], elem_id="vg-result")
                        gr.HTML(ui.legend_html(AUTO_THRESHOLD), elem_classes=["bare"])
                        region_output = gr.Image(label="Defectos detectados y mapa de calor (dónde se fijó la red)",
                                                 type="pil", interactive=False, height=320,
                                                 elem_id="vg-region")
                        detection_selector = gr.Radio(choices=[ALL_LABEL], value=ALL_LABEL, visible=False,
                                                      label="Ver un defecto (o haz clic sobre su recuadro en la imagen)")
                        zoom_output = gr.Image(label="Acercamiento de la zona seleccionada", type="pil",
                                               interactive=False, height=260, visible=False)
                        heatmap_toggle = gr.Checkbox(value=True, label="Mostrar mapa de calor (explicabilidad CAM)",
                                                     elem_id="vg-heatmap")
                        probs_output = gr.Label(label="Clases más probables", num_top_classes=3)
                        with gr.Accordion("🧾 Auditoría de la decisión (JSON)", open=False):
                            audit_output = gr.Code(label="Trazabilidad", language="json", value="{}")

                with gr.Accordion("📋 Bitácora de la sesión", open=False, elem_id="vg-log"):
                    history_output = gr.Dataframe(headers=HISTORY_HEADERS, value=[], interactive=False, wrap=True,
                                                  elem_classes=["history-table"])

            # ================= CÓMO USARLA =================
            with gr.Tab("📘 Cómo usarla", id="guia"):
                gr.HTML(ui.guide_html(AUTO_THRESHOLD, _pct(AUTO_ACCURACY)), elem_classes=["bare"])
                btn_start2 = gr.Button("🚀 Ir a Inspección", variant="primary", size="lg")

            # ================= HISTORIAL =================
            with gr.Tab("🗄️ Historial", id="historial"):
                storage_html = gr.HTML(storage_status(), elem_classes=["bare"])
                with gr.Row():
                    btn_refresh = gr.Button("🔄 Actualizar", variant="secondary", size="sm")
                    btn_export = gr.Button("📥 Exportar reporte CSV", variant="primary", size="sm")
                export_file = gr.File(label="Reporte exportado", interactive=False)
                db_ids_state = gr.State([])
                db_output = gr.Dataframe(headers=DB_HEADERS, value=[], interactive=False, wrap=True,
                                         elem_classes=["history-table"])
                gr.HTML("<div class='storage-status'>👆 Haz clic en una fila para ver los resultados y las fotos "
                        "de esa prueba (guardadas en la carpeta <code>uploads/</code>).</div>")
                saved_card = gr.HTML(elem_classes=["bare"])
                with gr.Row(elem_classes=["main-row"]):
                    saved_result = gr.Image(label="Resultado guardado", type="pil", interactive=False, height=300)
                    saved_original = gr.Image(label="Foto original", type="pil", interactive=False, height=300)

            # ================= ACERCA DE =================
            with gr.Tab("ℹ️ Acerca de", id="acerca"):
                gr.HTML(ui.about_html(), elem_classes=["bare"])

        gr.HTML(ui.footer_html(), elem_classes=["bare"])

        # ---------------- Eventos ----------------
        image_input.change(
            fn=on_image_change,
            inputs=[image_input, lot_input, criticality_input, history_state, stats_state, counter_state,
                    heatmap_toggle],
            outputs=[lot_input, test_id_input, current_state, region_output, result_html, probs_output,
                     audit_output, stats_html, history_output, history_state, stats_state, counter_state,
                     detection_selector, zoom_output],
            api_name="analizar",
        ).then(fn=on_refresh_db, inputs=[], outputs=[db_output, storage_html, db_ids_state])

        criticality_input.change(
            fn=on_criticality_change,
            inputs=[criticality_input, lot_input, test_id_input, current_state, history_state, stats_state,
                    heatmap_toggle],
            outputs=[result_html, audit_output, stats_html, history_output, history_state, stats_state, current_state,
                     region_output],
            api_name="recalcular_prioridad",
        ).then(
            fn=on_select_detection, inputs=[detection_selector, heatmap_toggle, current_state],
            outputs=[region_output, result_html, probs_output, zoom_output],
        ).then(fn=on_refresh_db, inputs=[], outputs=[db_output, storage_html, db_ids_state])

        detection_selector.change(fn=on_select_detection, inputs=[detection_selector, heatmap_toggle, current_state],
                                  outputs=[region_output, result_html, probs_output, zoom_output])
        region_output.select(fn=on_image_click, inputs=[current_state], outputs=[detection_selector])

        heatmap_toggle.change(fn=on_toggle_heatmap, inputs=[heatmap_toggle, detection_selector, current_state],
                              outputs=[region_output])
        btn_refresh.click(fn=on_refresh_db, inputs=[], outputs=[db_output, storage_html, db_ids_state])
        btn_export.click(fn=on_export_csv, inputs=[], outputs=[export_file])
        db_output.select(fn=on_db_select, inputs=[db_ids_state], outputs=[saved_card, saved_result, saved_original])
        demo.load(fn=on_refresh_db, inputs=[], outputs=[db_output, storage_html, db_ids_state])

        for _btn in (btn_start, btn_start2, btn_start3):
            _btn.click(fn=lambda: gr.Tabs(selected="inspeccion"), inputs=[], outputs=[main_tabs]).then(
                fn=None, inputs=None, outputs=None, js=ui_tour.JS_AUTOSTART)

        # Tutorial guiado de Inspección: se abre solo la primera vez y con el botón «Ver tutorial»
        tab_inspeccion.select(fn=None, inputs=None, outputs=None, js=ui_tour.JS_AUTOSTART)
        btn_tour.click(fn=None, inputs=None, outputs=None, js=ui_tour.JS_START)
        btn_guide.click(fn=lambda: gr.Tabs(selected="guia"), inputs=[], outputs=[main_tabs])
        btn_example.click(fn=on_try_example, inputs=[example_state], outputs=[image_input, example_state])

        btn_reset.click(
            fn=on_reset_form, inputs=[],
            outputs=[image_input, test_id_input, current_state, region_output, result_html, probs_output, audit_output,
                     detection_selector, zoom_output],
        )
        btn_clear.click(
            fn=on_clear_session, inputs=[],
            outputs=[stats_html, history_output, history_state, stats_state, counter_state],
        )

    return demo


FAVICON_PATH = os.path.join(PROJECT_DIR, "assets", "vigia_icon.png")


if __name__ == "__main__":
    app = build_app()
    app.launch(
        server_name="127.0.0.1",
        theme=get_theme(),
        css=CUSTOM_CSS + ui.UI_CSS + ui_tour.TOUR_CSS,
        js=ui_tour.tour_js(),
        favicon_path=FAVICON_PATH if os.path.exists(FAVICON_PATH) else None,
        show_error=True,
    )
