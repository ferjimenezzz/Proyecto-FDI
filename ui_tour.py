# ==============================================================================
# VIGÍA · Inspección inteligente de superficies metálicas
# PROYECTO 10 · UTEQ · Fundamentos de Inteligencia Artificial
# MODULO: ui_tour.py
# ==============================================================================
# Tutorial guiado (tour) de la pestaña de Inspección.
#
# Los pasos se definen aquí en Python (TOUR_STEPS). Cada paso apunta al
# elem_id de un componente de Gradio. tour_js() convierte esa lista en el
# script que dibuja el tour en el navegador: oscurece la pantalla, resalta el
# componente del paso actual y muestra una tarjeta con título, «n de N», barra
# de progreso y botones Atrás / Siguiente / Finalizar.
#
# - Se abre solo la primera vez que el usuario entra a Inspección
#   (se recuerda en localStorage del navegador).
# - Se puede volver a abrir con el botón «🧭 Ver tutorial».
# - Teclado: Esc cierra, ← y → navegan.
# - Si un componente está oculto (p. ej. aún no hay resultado), ese paso
#   se salta automáticamente.
# ==============================================================================

import json

TOUR_STORAGE_KEY = "vigia_tour_inspeccion_v1"

# target: selector CSS del componente (None = tarjeta centrada, sin resaltar nada)
TOUR_STEPS = [
    {
        "target": None,
        "title": "¡Bienvenido a Inspección!",
        "text": "Aquí analizas cada pieza en segundos. Te mostramos dónde está cada cosa. "
                "Puedes salir con <b>×</b> o con <b>Esc</b>, y volver a verlo cuando quieras "
                "con el botón <b>«🧭 Ver tutorial»</b>.",
    },
    {
        "target": "#vg-image",
        "title": "Fotografía de la pieza",
        "text": "Arrastra una foto aquí, pégala desde el portapapeles o tómala con la cámara. "
                "<b>El análisis empieza solo</b> en cuanto la imagen se carga; no hay que presionar ningún botón.",
    },
    {
        "target": "#vg-example",
        "title": "¿No tienes una foto a la mano?",
        "text": "Este botón carga una fotografía real de lámina de acero para ver el sistema en acción. "
                "Cada clic trae un ejemplo distinto.",
    },
    {
        "target": "#vg-crit",
        "title": "Criticidad del componente",
        "text": "Indica qué tan importante es la pieza: <b>Baja</b>, <b>Media</b> o <b>Crítica</b>. "
                "Si la cambias después del análisis, la prioridad y la recomendación se recalculan al instante.",
    },
    {
        "target": "#vg-ids",
        "title": "Lote e ID de prueba",
        "text": "Se llenan automáticamente con cada pieza. Puedes escribir tu propio número de lote; "
                "el ID es consecutivo y sirve para encontrar la prueba en el Historial.",
    },
    {
        "target": "#vg-actions",
        "title": "Nueva pieza y reiniciar",
        "text": "<b>Nueva pieza</b> limpia el formulario para la siguiente inspección. "
                "<b>Reiniciar sesión</b> pone en cero los contadores y la bitácora de esta sesión; "
                "lo que ya se guardó en la base de datos no se borra.",
    },
    {
        "target": "#vg-gallery",
        "title": "Galería de ejemplos",
        "text": "Fotografías reales de la base GC10-DET con distintos tipos de defecto. "
                "Haz clic en cualquiera para analizarla.",
    },
    {
        "target": "#vg-result",
        "title": "Resultado y alerta",
        "text": "Aquí aparece el defecto principal, su confianza, la prioridad con su color y la acción sugerida. "
                "Si la confianza es baja, la alerta pide que <b>un inspector</b> confirme el caso.",
    },
    {
        "target": "#vg-region",
        "title": "Defectos marcados en la foto",
        "text": "Cada defecto encontrado lleva un recuadro numerado del color de su prioridad. "
                "<b>Haz clic sobre un recuadro</b> para ver solo esa zona, su acercamiento y sus porcentajes.",
    },
    {
        "target": "#vg-heatmap",
        "title": "Mapa de calor",
        "text": "Muestra en qué zonas se fijó la red para decidir (explicabilidad CAM). "
                "Desactívalo si prefieres ver la foto limpia.",
    },
    {
        "target": "#vg-stats",
        "title": "Contadores de la sesión",
        "text": "Cuántas piezas llevas, cuántas decidió el sistema por sí solo, cuántas se enviaron a inspector, "
                "cuántas alertas altas o críticas hubo y cuántas piezas salieron conformes.",
    },
    {
        "target": "#vg-log",
        "title": "Bitácora de la sesión",
        "text": "Lista de las piezas analizadas en esta sesión. Todas se guardan también en la pestaña "
                "<b>Historial</b>, donde puedes ver sus fotos y exportar el reporte a CSV. ¡Listo, ya puedes empezar!",
    },
]

TOUR_CSS = """
.tour-row { justify-content: flex-end; margin: -4px 0 -2px; }
.vt-block { position: fixed; inset: 0; z-index: 9990; background: transparent; }
.vt-shade { position: fixed; inset: 0; z-index: 9991; background: rgba(15, 23, 42, .55); display: none; }
.vt-ring { position: fixed; z-index: 9992; border-radius: 12px; pointer-events: none; display: none;
  box-shadow: 0 0 0 3px var(--button-primary-background-fill, #2563eb), 0 0 0 200vmax rgba(15, 23, 42, .55);
  transition: top .25s ease, left .25s ease, width .25s ease, height .25s ease; }
.vt-pop { position: fixed; z-index: 9993; width: min(360px, calc(100vw - 24px)); box-sizing: border-box;
  background: var(--background-fill-primary, #fff); color: var(--body-text-color, #0f172a);
  border: 1px solid var(--border-color-primary, #e2e8f0); border-radius: 14px; padding: 16px 16px 14px;
  box-shadow: 0 18px 40px rgba(0, 0, 0, .28); font-size: 14px; line-height: 1.5;
  transition: top .25s ease, left .25s ease; }
.vt-head { display: flex; align-items: flex-start; gap: 10px; }
.vt-title { flex: 1; font-weight: 700; font-size: 15px; }
.vt-count { font-size: 12px; opacity: .6; white-space: nowrap; padding-top: 2px; }
.vt-x { background: none; border: 0; color: inherit; font-size: 20px; line-height: 1; cursor: pointer;
  opacity: .6; padding: 0 2px; }
.vt-x:hover { opacity: 1; }
.vt-bar { height: 4px; border-radius: 4px; margin: 10px 0 12px; background: var(--border-color-primary, #e2e8f0);
  overflow: hidden; }
.vt-bar span { display: block; height: 100%; width: 0; border-radius: 4px;
  background: var(--button-primary-background-fill, #2563eb); transition: width .25s ease; }
.vt-body { opacity: .9; }
.vt-foot { display: flex; justify-content: flex-end; gap: 8px; margin-top: 14px; }
.vt-btn { border-radius: 8px; padding: 7px 14px; font-size: 13px; font-weight: 600; cursor: pointer;
  border: 1px solid var(--border-color-primary, #cbd5e1); background: transparent; color: inherit; }
.vt-next { border-color: transparent; background: var(--button-primary-background-fill, #2563eb);
  color: var(--button-primary-text-color, #fff); }
.vt-btn:focus-visible, .vt-x:focus-visible { outline: 2px solid var(--button-primary-background-fill, #2563eb);
  outline-offset: 2px; }
@media (prefers-reduced-motion: reduce) { .vt-ring, .vt-pop, .vt-bar span { transition: none; } }
"""

_TOUR_JS = r"""
() => {
  if (window.vigiaTour) return;
  const STEPS = __STEPS__;
  const KEY = __KEY__;
  let idx = 0, active = false, ui = null, order = [], dismissed = false;

  const store = {
    done() { try { return localStorage.getItem(KEY) === "1"; } catch (e) { return false; } },
    mark() { try { localStorage.setItem(KEY, "1"); } catch (e) {} },
  };
  const find = (sel) => (sel ? document.querySelector(sel) : null);
  const shown = (el) => { if (!el) return false; const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };

  function build() {
    const block = document.createElement("div"); block.className = "vt-block";
    const shade = document.createElement("div"); shade.className = "vt-shade";
    const ring = document.createElement("div"); ring.className = "vt-ring";
    const pop = document.createElement("div"); pop.className = "vt-pop";
    pop.setAttribute("role", "dialog"); pop.setAttribute("aria-modal", "true");
    pop.innerHTML =
      '<div class="vt-head"><div class="vt-title"></div><div class="vt-count"></div>' +
      '<button class="vt-x" aria-label="Cerrar tutorial">×</button></div>' +
      '<div class="vt-bar"><span></span></div><div class="vt-body"></div>' +
      '<div class="vt-foot"><button class="vt-btn vt-prev">Atrás</button>' +
      '<button class="vt-btn vt-next">Siguiente</button></div>';
    document.body.append(block, shade, ring, pop);
    pop.querySelector(".vt-x").onclick = () => end();
    pop.querySelector(".vt-prev").onclick = () => go(idx - 1);
    pop.querySelector(".vt-next").onclick = () => (idx >= order.length - 1 ? end() : go(idx + 1));
    return { block, shade, ring, pop };
  }

  function place() {
    if (!active) return;
    const step = STEPS[order[idx]];
    const el = find(step.target);
    const { shade, ring, pop } = ui;
    const vw = window.innerWidth, vh = window.innerHeight, m = 12, pad = 6;
    const pw = pop.offsetWidth, ph = pop.offsetHeight;
    if (!el || !shown(el)) {
      ring.style.display = "none"; shade.style.display = "block";
      pop.style.left = Math.max(m, (vw - pw) / 2) + "px";
      pop.style.top = Math.max(m, (vh - ph) / 2) + "px";
      return;
    }
    shade.style.display = "none"; ring.style.display = "block";
    const r = el.getBoundingClientRect();
    const top = Math.max(r.top - pad, 4), bottom = Math.min(r.bottom + pad, vh - 4);
    ring.style.left = (r.left - pad) + "px"; ring.style.top = top + "px";
    ring.style.width = (r.width + pad * 2) + "px"; ring.style.height = Math.max(bottom - top, 0) + "px";
    const clampX = (x) => Math.min(Math.max(x, m), vw - pw - m);
    const clampY = (y) => Math.min(Math.max(y, m), vh - ph - m);
    let x, y;
    if (bottom + m + ph <= vh) { y = bottom + m; x = clampX(r.left + r.width / 2 - pw / 2); }
    else if (top - m - ph >= 0) { y = top - m - ph; x = clampX(r.left + r.width / 2 - pw / 2); }
    else if (r.right + pad + m + pw <= vw) { x = r.right + pad + m; y = clampY(r.top); }
    else if (r.left - pad - m - pw >= 0) { x = r.left - pad - m - pw; y = clampY(r.top); }
    else { x = clampX((vw - pw) / 2); y = vh - ph - m; }
    pop.style.left = x + "px"; pop.style.top = y + "px";
  }

  function go(n) {
    if (n < 0 || n >= order.length) return;
    idx = n;
    const step = STEPS[order[idx]];
    const { pop } = ui;
    pop.querySelector(".vt-title").textContent = step.title;
    pop.querySelector(".vt-body").innerHTML = step.text;
    pop.querySelector(".vt-count").textContent = (idx + 1) + " de " + order.length;
    pop.querySelector(".vt-bar span").style.width = ((idx + 1) / order.length * 100) + "%";
    pop.querySelector(".vt-prev").style.visibility = idx === 0 ? "hidden" : "visible";
    pop.querySelector(".vt-next").textContent = idx === order.length - 1 ? "Finalizar" : "Siguiente";
    const el = find(step.target);
    if (el && shown(el)) {
      const r = el.getBoundingClientRect();
      if (r.top < 70 || r.bottom > window.innerHeight - 40) {
        el.scrollIntoView({ block: r.height > window.innerHeight * 0.6 ? "start" : "center", behavior: "auto" });
      }
    }
    place();
    setTimeout(place, 380);
    pop.querySelector(".vt-next").focus({ preventScroll: true });
  }

  function onKey(e) {
    if (!active) return;
    if (e.key === "Escape") { e.preventDefault(); end(); }
    else if (e.key === "ArrowRight") { e.preventDefault(); idx >= order.length - 1 ? end() : go(idx + 1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); go(idx - 1); }
  }

  function start() {
    if (active) return;
    order = STEPS.map((s, i) => i).filter((i) => !STEPS[i].target || shown(find(STEPS[i].target)));
    if (!order.length) return;
    ui = build(); active = true;
    window.addEventListener("resize", place);
    window.addEventListener("scroll", place, true);
    document.addEventListener("keydown", onKey, true);
    go(0);
  }

  function end() {
    if (!active) return;
    active = false; dismissed = true; store.mark();
    window.removeEventListener("resize", place);
    window.removeEventListener("scroll", place, true);
    document.removeEventListener("keydown", onKey, true);
    Object.values(ui).forEach((n) => n.remove());
    ui = null;
  }

  // Primera visita a Inspección: espera a que la pestaña esté visible y abre el tour una sola vez.
  function autoStart() {
    if (dismissed || store.done() || active) return;
    let tries = 0;
    const wait = () => {
      if (shown(find("#vg-image"))) start();
      else if (++tries < 20) setTimeout(wait, 150);
    };
    setTimeout(wait, 250);
  }

  window.vigiaTour = { start, end, autoStart };

  // Respaldo: sin importar cómo se llegó a Inspección (clic en la pestaña, botón «Probar ahora»,
  // recarga de la página con la pestaña ya abierta), revisa cada poco si la pestaña está visible.
  const watcher = setInterval(() => {
    if (dismissed || store.done()) { clearInterval(watcher); return; }
    if (!active && shown(find("#vg-image"))) start();
  }, 700);
}
"""

# Código JS listo para usar en eventos de Gradio (fn=None, js=...)
JS_START = "() => { window.vigiaTour && window.vigiaTour.start(); }"
JS_AUTOSTART = "() => { window.vigiaTour && window.vigiaTour.autoStart(); }"


def tour_js() -> str:
    """Script que se pasa a launch(js=...): define window.vigiaTour con los pasos de TOUR_STEPS."""
    return (_TOUR_JS.replace("__STEPS__", json.dumps(TOUR_STEPS, ensure_ascii=False))
                    .replace("__KEY__", json.dumps(TOUR_STORAGE_KEY)))
