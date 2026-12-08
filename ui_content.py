# ==============================================================================
# VIGÍA · Inspección inteligente de superficies metálicas
# PROYECTO 10 · UTEQ · Fundamentos de Inteligencia Artificial
# MODULO: ui_content.py
# ==============================================================================
# Contenido estático de la interfaz: página de inicio, guía de uso, catálogo de
# defectos, leyenda de alertas y sección "Acerca de". Se separa de app.py para
# que la lógica de la aplicación quede limpia.
# ==============================================================================

import base64
import os
from typing import Optional

PRODUCT_NAME = "Vigía"
TAGLINE = "Inspección inteligente de superficies metálicas"
PITCH = "Detecta, prioriza y decide en segundos qué hacer con cada pieza."
TEAM = ["Kevin Cruz Hernández", "Montserrat Oliva Rodríguez", "Citlali Vite Merino", "Fernando Jimenez Angeles"]

_HERE = os.path.dirname(os.path.abspath(__file__))
_GC10 = os.path.join(_HERE, "samples", "gc10")

# (archivo de muestra, nombre, descripción, grupo de severidad)
DEFECT_CATALOG = [
    ("punching_hole", "Perforación", "Agujero no deseado por falla del troquel.", "Estructural"),
    ("crescent_gap", "Hueco en media luna", "Corte en forma de media luna en el borde de la lámina.", "Estructural"),
    ("crease", "Pliegue", "Doblez transversal que se forma al desenrollar la bobina.", "Estructural"),
    ("waist_folding", "Doblez de cintura", "Arruga o pliegue por baja resistencia local del material.", "Estructural"),
    ("inclusion", "Inclusión", "Partícula ajena incrustada en la superficie del acero.", "Material"),
    ("rolled_pit", "Picadura de laminado", "Hundimientos periódicos causados por rodillos dañados.", "Material"),
    ("welding_line", "Línea de soldadura", "Costura que une dos bobinas; debe cortarse.", "Proceso"),
    ("water_spot", "Mancha de agua", "Residuo de humedad que queda al secarse la lámina.", "Cosmético"),
    ("oil_spot", "Mancha de aceite", "Contaminación por lubricante de la maquinaria.", "Cosmético"),
    ("silk_spot", "Mancha sedosa", "Marcas onduladas por presión o temperatura irregular del rodillo.", "Cosmético"),
    ("conforme", "Superficie conforme", "Sin defectos: la pieza puede continuar en producción.", "Sin defecto"),
]
GROUP_CLASS = {"Estructural": "g-struct", "Material": "g-mat", "Proceso": "g-proc", "Cosmético": "g-cosm",
               "Sin defecto": "g-ok"}


def _thumb(name: str) -> Optional[str]:
    path = os.path.join(_GC10, f"recorte_{name}.png")
    if not os.path.exists(path):
        return None
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def brand_bar(model_name: str, metrics_html: str) -> str:
    """Barra superior con la marca y la ficha del modelo activo."""
    return f"""
    <div class="brand-bar">
      <div class="brand">
        <div class="brand-mark">{LOGO_SVG}</div>
        <div>
          <div class="brand-name">{PRODUCT_NAME}</div>
          <div class="brand-tag">{TAGLINE}</div>
        </div>
      </div>
      <div class="model-card">
        <div class="model-name">🧠 {model_name}</div>
        <div class="metrics">{metrics_html}</div>
      </div>
    </div>"""


LOGO_SVG = """<svg viewBox="0 0 48 48" width="34" height="34" aria-hidden="true">
  <defs><linearGradient id="vg" x1="0" y1="0" x2="1" y2="1">
    <stop offset="0" stop-color="#2563eb"/><stop offset="1" stop-color="#7c3aed"/></linearGradient></defs>
  <path d="M4 24 C10 12, 38 12, 44 24 C38 36, 10 36, 4 24 Z" fill="none" stroke="url(#vg)" stroke-width="3.5"/>
  <circle cx="24" cy="24" r="7.5" fill="url(#vg)"/>
  <circle cx="26.5" cy="21.5" r="2.2" fill="#fff"/>
</svg>"""


def landing_html(global_acc: str, auto_acc: str, to_inspector: str) -> str:
    """Página de inicio (presentación del producto)."""
    cards = "".join(
        f"""<div class="defect-card">
              {f'<img src="{_thumb(f)}" alt="{n}">' if _thumb(f) else '<div class="noimg"></div>'}
              <div class="defect-body"><div class="defect-name">{n}</div>
              <div class="defect-desc">{d}</div><span class="group {GROUP_CLASS[g]}">{g}</span></div>
            </div>"""
        for f, n, d, g in DEFECT_CATALOG)
    return f"""
    <section class="hero">
      <div class="hero-text">
        <span class="eyebrow">Control de calidad con visión por computadora</span>
        <h1>{PRODUCT_NAME}: <span class="grad">{TAGLINE.lower()}</span></h1>
        <p class="lead">{PITCH} Sube la foto de una pieza: {PRODUCT_NAME} encuentra los defectos, los marca en la imagen,
        asigna una prioridad según qué tan crítica es la pieza y, cuando no está seguro, la envía a un inspector.</p>
      </div>
      <div class="hero-visual" aria-hidden="true">
        <div class="hv-step"><span>📷</span>Foto</div><div class="hv-arrow">→</div>
        <div class="hv-step"><span>🧠</span>IA</div><div class="hv-arrow">→</div>
        <div class="hv-step"><span>🚦</span>Decisión</div>
      </div>
    </section>
<!--SPLIT-->
    <section class="block">
      <h2>¿Cómo funciona?</h2>
      <div class="steps">
        <div class="step"><div class="step-n">1</div><h3>Sube la foto</h3>
          <p>Arrastra una imagen, pégala o tómala con la cámara. El análisis empieza solo, sin botones.</p></div>
        <div class="step"><div class="step-n">2</div><h3>La IA detecta y marca</h3>
          <p>Un ensamble de 3 redes neuronales revisa la foto por secciones, numera cada defecto y muestra un mapa de calor
          de dónde se fijó.</p></div>
        <div class="step"><div class="step-n">3</div><h3>Decide y registra</h3>
          <p>Un motor de reglas de calidad asigna prioridad y acción. Cada prueba se guarda con su foto para auditoría.</p></div>
      </div>
    </section>

    <section class="block">
      <h2>Beneficios</h2>
      <div class="benefits">
        <div class="benefit"><span>⚡</span><h3>Rápido</h3><p>Resultados en segundos, sin llenar formularios: lote e ID se generan solos.</p></div>
        <div class="benefit"><span>🛡️</span><h3>Decisiones seguras</h3><p>Si la IA no está segura, no adivina: aparta la pieza para un inspector.</p></div>
        <div class="benefit"><span>🔍</span><h3>Explicable</h3><p>El mapa de calor muestra en qué zona se basó la red para decidir.</p></div>
        <div class="benefit"><span>🗂️</span><h3>Trazable</h3><p>Historial en la nube con foto, resultado y recomendación; exportable a Excel.</p></div>
      </div>
    </section>

    <section class="block">
      <h2>Desempeño medido</h2>
      <div class="stat-row">
        <div class="stat"><div class="stat-v">{global_acc}</div><div class="stat-l">de exactitud global en fotos de prueba nunca vistas</div></div>
        <div class="stat"><div class="stat-v">{auto_acc}</div><div class="stat-l">de exactitud en las decisiones que toma solo</div></div>
        <div class="stat"><div class="stat-v">{to_inspector}</div><div class="stat-l">de los casos se envían a un inspector</div></div>
      </div>
      <p class="fine">Medido con el conjunto de prueba de GC10-DET (595 recortes de fotos que el modelo no vio al entrenar).</p>
    </section>

    <section class="block">
      <h2>Defectos que reconoce</h2>
      <p class="sub">Entrenado con fotografías reales de lámina de acero (GC10-DET). La gravedad se ajusta según la criticidad de la pieza.</p>
      <div class="defect-grid">{cards}</div>
    </section>"""


def onboarding_html() -> str:
    """Guía corta de 3 pasos arriba de la pestaña de inspección."""
    return """
    <div class="onboard">
      <div class="ob"><span class="ob-n">1</span><div><b>Sube la foto</b><br><small>o usa «Probar con un ejemplo»</small></div></div>
      <div class="ob"><span class="ob-n">2</span><div><b>Elige la criticidad</b><br><small>qué tan importante es la pieza</small></div></div>
      <div class="ob"><span class="ob-n">3</span><div><b>Revisa el resultado</b><br><small>alerta, defectos y acción sugerida</small></div></div>
    </div>"""


def legend_html(threshold: float) -> str:
    """Leyenda de colores de las alertas."""
    return f"""
    <details class="legend"><summary>🎨 ¿Qué significa cada color?</summary>
      <ul>
        <li><span class="dot" style="background:#dc2626"></span><b>Rojo · Urgente:</b> defecto estructural en pieza crítica. Detener la línea.</li>
        <li><span class="dot" style="background:#ea580c"></span><b>Naranja · Alta:</b> segregar la pieza y avisar a calidad.</li>
        <li><span class="dot" style="background:#ca8a04"></span><b>Amarillo · Media:</b> inspección intermedia o limpieza.</li>
        <li><span class="dot" style="background:#16a34a"></span><b>Verde · Baja / conforme:</b> la pieza continúa con registro.</li>
        <li><span class="dot" style="background:#7c3aed"></span><b>Morado · Inspector:</b> confianza menor a {threshold:.0f}%; una persona confirma.</li>
      </ul>
    </details>"""


def guide_html(threshold: float, auto_acc: str) -> str:
    """Pestaña 'Cómo usarla': guía, lectura de resultados, FAQ y limitaciones."""
    return f"""
    <section class="block">
      <h2>Guía rápida</h2>
      <ol class="guide">
        <li><b>Abre la pestaña «Inspección».</b> Arriba verás los contadores de la sesión.</li>
        <li><b>Carga la foto de la pieza.</b> Arrástrala, pégala (Ctrl+V), súbela o tómala con la cámara. Si no tienes fotos,
          presiona <b>«Probar con un ejemplo»</b> o elige una miniatura de la galería.</li>
        <li><b>Elige la criticidad del componente</b> (Baja, Media o Crítica). Puedes cambiarla después: la prioridad se recalcula sola.</li>
        <li><b>Lee la alerta</b> en la parte superior del resultado y la <b>recomendación operativa</b>.</li>
        <li><b>Si hay varios defectos</b>, usa los botones numerados o haz clic sobre un recuadro en la imagen para ver solo ese, con su acercamiento.</li>
        <li><b>Consulta y exporta</b> las pruebas anteriores en la pestaña «Historial» (clic en una fila para ver sus fotos).</li>
      </ol>
    </section>

    <section class="block">
      <h2>Cómo leer el resultado</h2>
      <div class="benefits">
        <div class="benefit"><span>📊</span><h3>Confianza</h3><p>Qué tan seguro está el modelo. La rayita en la barra marca el umbral de {threshold:.0f}%.
          Arriba de él, la decisión es automática (~{auto_acc} de exactitud); abajo, la decide un inspector.</p></div>
        <div class="benefit"><span>🌡️</span><h3>Mapa de calor</h3><p>Las zonas rojas son las que más pesaron en la decisión de la red.
          Puedes ocultarlo con la casilla «Mostrar mapa de calor».</p></div>
        <div class="benefit"><span>🔢</span><h3>Defectos numerados</h3><p>Cada recuadro es un defecto distinto, con el color de su prioridad.
          El resultado principal es el más grave.</p></div>
        <div class="benefit"><span>✍️</span><h3>Firma de supervisor</h3><p>Algunos casos graves piden autorización humana aunque la IA esté segura.</p></div>
      </div>
    </section>

    <section class="block">
      <h2>Criticidad y prioridad</h2>
      <table class="matrix">
        <thead><tr><th>Tipo de defecto</th><th>Pieza Baja</th><th>Pieza Media</th><th>Pieza Crítica</th></tr></thead>
        <tbody>
          <tr><td>Estructural (perforación, media luna, pliegue, doblez)</td><td>Media</td><td>Alta</td><td>Urgente</td></tr>
          <tr><td>Material (inclusión, picadura de laminado)</td><td>Baja</td><td>Media</td><td>Alta</td></tr>
          <tr><td>Proceso (línea de soldadura)</td><td>Baja</td><td>Media</td><td>Alta</td></tr>
          <tr><td>Cosmético (manchas de agua, aceite, sedosa)</td><td>Baja</td><td>Media</td><td>Alta</td></tr>
          <tr><td>Superficie conforme</td><td>Baja</td><td>Baja</td><td>Baja</td></tr>
        </tbody>
      </table>
    </section>

    <section class="block">
      <h2>Preguntas frecuentes</h2>
      <details class="faq"><summary>¿Qué pasa si el modelo no está seguro?</summary>
        <p>Si la confianza es menor a {threshold:.0f}%, {PRODUCT_NAME} no toma la decisión: muestra la alerta morada
        «Revisión de inspector requerida» y la prueba queda marcada así en el historial.</p></details>
      <details class="faq"><summary>¿Dónde se guardan mis fotos y resultados?</summary>
        <p>Las fotos (original y resultado) se guardan en la carpeta <code>uploads/</code> del equipo donde corre {PRODUCT_NAME}.
        Los datos de cada prueba se guardan en la base de datos en la nube junto con la ruta de sus fotos.</p></details>
      <details class="faq"><summary>¿Puedo exportar los resultados?</summary>
        <p>Sí. En «Historial» presiona «Exportar reporte CSV»; el archivo abre directo en Excel.</p></details>
      <details class="faq"><summary>¿Por qué una foto tarda más que otra?</summary>
        <p>Las fotos grandes se revisan por secciones para no perder defectos pequeños; un recorte tarda menos de un segundo
        y una foto completa unos segundos.</p></details>
      <details class="faq"><summary>¿Qué tipo de fotos funcionan mejor?</summary>
        <p>Fotos de lámina de acero, enfocadas, con iluminación pareja y la superficie ocupando casi toda la imagen.</p></details>
    </section>

    <section class="block limits">
      <h2>Limitaciones</h2>
      <ul>
        <li>Está entrenado con lámina de acero laminado (GC10-DET). En otros materiales o fotos muy distintas la confianza baja y el caso pasa a inspector.</li>
        <li>No reconoce defectos fuera de su catálogo, como quemaduras o decoloración por calor: los asocia con la clase más parecida.</li>
        <li>Es una herramienta de apoyo: la decisión final sobre piezas críticas siempre corresponde al personal de calidad.</li>
      </ul>
    </section>"""


def about_html() -> str:
    """Pestaña 'Acerca de': equipo y tecnología."""
    team = "".join(f"<div class='member'><div class='avatar'>{n.split()[0][0]}{n.split()[1][0]}</div><div>{n}</div></div>"
                   for n in TEAM)
    return f"""
    <section class="block">
      <h2>Acerca de {PRODUCT_NAME}</h2>
      <p class="sub">{PRODUCT_NAME} es un sistema híbrido de apoyo a la inspección de calidad: una red neuronal percibe los
      defectos y un motor de reglas determinista decide la prioridad y la acción, con supervisión humana en los casos dudosos.</p>
      <h3>Equipo</h3>
      <div class="team">{team}</div>
    </section>
    <section class="block">
      <h2>Tecnología</h2>
      <div class="tech">
        <span>Python</span><span>Gradio</span><span>PyTorch (entrenamiento)</span><span>ONNX Runtime</span>
        <span>CNN propia + ResNet18 + EfficientNet-B2</span><span>CAM (explicabilidad)</span><span>Supabase</span>
        <span>GC10-DET</span>
      </div>
    </section>"""


def footer_html() -> str:
    return f"""<div class="footer-text"><b>{PRODUCT_NAME}</b> · {TAGLINE}<br>{' · '.join(TEAM)}</div>"""


UI_CSS = """
/* ---------- Bloques HTML sin marco (el diseño lo da su propio contenido) ---------- */
.bare, .bare > .html-container, .bare .prose { background: transparent !important; border: none !important;
  box-shadow: none !important; padding: 0 !important; }
.bare .prose { max-width: none !important; }
footer { display: none !important; }       /* oculta "Usar vía API · Construido con Gradio" */
html, body { overflow-x: hidden; }          /* evita desplazamiento lateral en celular */

/* ---------- Marca ---------- */
.brand-bar { display: flex; flex-wrap: wrap; gap: 14px; align-items: center; justify-content: space-between;
  padding: 14px 18px; border-radius: 16px; border: 1px solid var(--border-color-primary); background: var(--block-background-fill); }
.brand { display: flex; gap: 12px; align-items: center; }
.brand-mark { width: 48px; height: 48px; display: grid; place-items: center; border-radius: 14px;
  background: color-mix(in srgb, #2563eb 12%, transparent); }
.brand-name { font-size: 1.5rem; font-weight: 800; letter-spacing: -.02em; line-height: 1; }
.brand-tag { font-size: .85rem; opacity: .7; margin-top: 3px; }

/* ---------- Pestañas principales ---------- */
.main-tabs > .tab-wrapper button, .main-tabs button[role=tab] { font-weight: 600 !important; font-size: .95rem !important; }

/* ---------- Inicio ---------- */
.hero { display: flex; flex-wrap: wrap; gap: 24px; align-items: center; justify-content: space-between;
  padding: clamp(20px, 4vw, 44px); border-radius: 20px; border: 1px solid var(--border-color-primary);
  background: radial-gradient(1200px 400px at 0% 0%, color-mix(in srgb, #2563eb 16%, transparent), transparent 60%),
              radial-gradient(800px 400px at 100% 100%, color-mix(in srgb, #7c3aed 14%, transparent), transparent 60%),
              var(--block-background-fill); }
.hero-text { flex: 1 1 420px; }
.eyebrow { display: inline-block; font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
  padding: 4px 10px; border-radius: 99px; background: color-mix(in srgb, #2563eb 14%, transparent); }
.hero h1 { font-size: clamp(1.8rem, 4.5vw, 3rem); line-height: 1.08; margin: 14px 0 12px; font-weight: 800; letter-spacing: -.02em; }
.grad { background: linear-gradient(90deg, #2563eb, #7c3aed); -webkit-background-clip: text; background-clip: text; color: transparent; }
.lead { font-size: clamp(1rem, 1.6vw, 1.15rem); line-height: 1.55; opacity: .85; max-width: 62ch; }
.hero-visual { flex: 0 0 auto; display: flex; align-items: center; justify-content: center; gap: 8px; flex-wrap: nowrap; }
@media (max-width: 520px) {
  .hero-visual { width: 100%; gap: 4px; justify-content: space-between; }
  .hv-step { width: 66px !important; height: 66px !important; font-size: .75rem !important; }
  .hv-step span { font-size: 1.4rem; }
}
.hv-step { display: grid; place-items: center; gap: 4px; width: 84px; height: 84px; border-radius: 18px; font-weight: 700; font-size: .85rem;
  background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary); }
.hv-step span { font-size: 1.8rem; }
.hv-arrow { font-size: 1.4rem; opacity: .5; }
.cta-row { display: flex; flex-wrap: wrap; gap: 10px; }
.block { margin-top: 8px; padding: clamp(16px, 3vw, 28px); border-radius: 18px; border: 1px solid var(--border-color-primary);
  background: var(--block-background-fill); }
.block h2 { margin: 0 0 14px; font-size: clamp(1.2rem, 2.4vw, 1.55rem); font-weight: 800; }
.block h3 { margin: 6px 0 6px; font-size: 1.02rem; }
.sub { opacity: .75; margin-top: -6px; }
.steps, .benefits { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 12px; }
.step, .benefit { padding: 16px; border-radius: 14px; background: var(--background-fill-secondary); }
.step p, .benefit p { margin: 0; opacity: .8; line-height: 1.45; font-size: .92rem; }
.step-n { width: 32px; height: 32px; border-radius: 99px; display: grid; place-items: center; font-weight: 800; color: #fff;
  background: linear-gradient(135deg, #2563eb, #7c3aed); }
.benefit > span { font-size: 1.6rem; }
.stat-row { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 12px; }
.stat { padding: 18px; border-radius: 14px; background: var(--background-fill-secondary); }
.stat-v { font-size: clamp(1.8rem, 4vw, 2.4rem); font-weight: 800; background: linear-gradient(90deg, #2563eb, #7c3aed);
  -webkit-background-clip: text; background-clip: text; color: transparent; }
.stat-l { opacity: .8; font-size: .9rem; }
.fine { font-size: .78rem; opacity: .6; margin: 10px 0 0; }
.defect-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(150px, 1fr)); gap: 12px; }
.defect-card { border-radius: 14px; overflow: hidden; background: var(--background-fill-secondary); border: 1px solid var(--border-color-primary); }
.defect-card img, .defect-card .noimg { width: 100%; aspect-ratio: 4 / 3; object-fit: cover; display: block; background: #0002; }
.defect-body { padding: 10px 12px 12px; }
.defect-name { font-weight: 700; }
.defect-desc { font-size: .82rem; opacity: .78; margin: 4px 0 8px; line-height: 1.35; }
.group { font-size: .72rem; font-weight: 700; padding: 2px 8px; border-radius: 99px; }
.g-struct { background: color-mix(in srgb, #dc2626 22%, transparent); }
.g-mat { background: color-mix(in srgb, #ea580c 22%, transparent); }
.g-proc { background: color-mix(in srgb, #2563eb 20%, transparent); }
.g-cosm { background: color-mix(in srgb, #ca8a04 24%, transparent); }
.g-ok { background: color-mix(in srgb, #16a34a 22%, transparent); }

/* ---------- Inspección ---------- */
.onboard { display: grid; grid-template-columns: repeat(auto-fit, minmax(180px, 1fr)); gap: 10px; }
.ob { display: flex; gap: 10px; align-items: center; padding: 10px 12px; border-radius: 12px;
  background: var(--block-background-fill); border: 1px solid var(--border-color-primary); }
.ob small { opacity: .7; }
.ob-n { min-width: 30px; height: 30px; border-radius: 99px; display: grid; place-items: center; font-weight: 800; color: #fff;
  background: linear-gradient(135deg, #2563eb, #7c3aed); }
.legend { margin-top: 4px; padding: 10px 14px; border-radius: 12px; background: var(--block-background-fill);
  border: 1px solid var(--border-color-primary); font-size: .9rem; }
.legend summary { cursor: pointer; font-weight: 600; }
.legend ul { list-style: none; padding: 0; margin: 8px 0 0; display: grid; gap: 6px; }
.dot { display: inline-block; width: 12px; height: 12px; border-radius: 99px; margin-right: 8px; vertical-align: middle; }

/* ---------- Guía ---------- */
.guide { line-height: 1.6; padding-left: 1.2rem; }
.guide li { margin-bottom: 6px; }
.matrix { width: 100%; border-collapse: collapse; font-size: .92rem; }
.matrix th, .matrix td { padding: 8px 10px; border-bottom: 1px solid var(--border-color-primary); text-align: left; }
.matrix th { font-size: .8rem; text-transform: uppercase; letter-spacing: .05em; opacity: .7; }
.faq { padding: 10px 14px; border-radius: 12px; background: var(--background-fill-secondary); margin-bottom: 8px; }
.faq summary { cursor: pointer; font-weight: 600; }
.faq p { margin: 8px 0 2px; opacity: .85; line-height: 1.5; }
.limits ul { line-height: 1.6; }

/* ---------- Acerca de ---------- */
.team { display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 10px; }
.member { display: flex; gap: 10px; align-items: center; padding: 12px; border-radius: 12px; background: var(--background-fill-secondary); font-weight: 600; }
.avatar { width: 40px; height: 40px; border-radius: 99px; display: grid; place-items: center; color: #fff; font-weight: 800;
  background: linear-gradient(135deg, #2563eb, #7c3aed); }
.tech { display: flex; flex-wrap: wrap; gap: 8px; }
.tech span { padding: 6px 12px; border-radius: 99px; background: var(--background-fill-secondary); font-size: .88rem; }
@media (max-width: 640px) { .matrix { font-size: .8rem; } .matrix th, .matrix td { padding: 6px; } }
"""
