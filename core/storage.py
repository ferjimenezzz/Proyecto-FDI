# ==============================================================================
# PROYECTO 10: DETECTOR INTELIGENTE DE DEFECTOS SUPERFICIALES EN PIEZAS INDUSTRIALES
# INSTITUCIÓN: UNIVERSIDAD TECNOLÓGICA DE QUERÉTARO (UTEQ)
# MODULO: core/storage.py
# ==============================================================================
# RESUMEN DEL ARCHIVO:
# Persistencia de la bitácora de inspecciones.
# - SupabaseStore: guarda en la tabla `inspecciones` de Supabase vía su API REST
#   (PostgREST). Se activa con SUPABASE_URL y SUPABASE_KEY en el archivo .env.
# - SQLiteStore: respaldo local (data/inspecciones.db) cuando no hay Supabase
#   configurado o la red falla, para que la app nunca pierda registros.
# ==============================================================================

import csv
import json
import os
import sqlite3
import tempfile
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLE = "inspecciones"
COLUMNS = ["id", "created_at", "lote", "test_id", "defecto", "confianza", "criticidad", "prioridad",
           "decision", "requiere_firma", "num_defectos", "detecciones", "recomendacion", "modelo",
           "imagen_url", "imagen_resultado_url"]

# SQL para crear la tabla en Supabase (SQL Editor). También está en docs/supabase_schema.sql
SUPABASE_SCHEMA_SQL = """
create table if not exists public.inspecciones (
  id uuid primary key,
  created_at timestamptz not null default now(),
  lote text, test_id text, defecto text, confianza real, criticidad text, prioridad text,
  decision text, requiere_firma boolean, num_defectos int, detecciones jsonb,
  recomendacion text, modelo text,
  imagen_url text, imagen_resultado_url text
);
alter table public.inspecciones enable row level security;
create policy "app_select" on public.inspecciones for select to anon using (true);
create policy "app_insert" on public.inspecciones for insert to anon with check (true);
create policy "app_update" on public.inspecciones for update to anon using (true) with check (true);
"""


def load_env(path: Optional[str] = None) -> None:
    """Carga variables KEY=VALUE de un archivo .env (sin dependencias externas)."""
    path = path or os.path.join(PROJECT_DIR, ".env")
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


class SQLiteStore:
    """Respaldo local en SQLite."""
    name = "SQLite local"

    def __init__(self, path: Optional[str] = None):
        self.path = path or os.environ.get("INSPECCIONES_DB") or os.path.join(PROJECT_DIR, "data", "inspecciones.db")
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        with sqlite3.connect(self.path) as con:
            con.execute(f"""create table if not exists {TABLE} (
                id text primary key, created_at text, lote text, test_id text, defecto text, confianza real,
                criticidad text, prioridad text, decision text, requiere_firma integer, num_defectos integer,
                detecciones text, recomendacion text, modelo text, imagen_url text, imagen_resultado_url text)""")
            # Migración de bases creadas antes de guardar las rutas de imagen
            existing = {r[1] for r in con.execute(f"pragma table_info({TABLE})")}
            for col in ("imagen_url", "imagen_resultado_url"):
                if col not in existing:
                    con.execute(f"alter table {TABLE} add column {col} text")

    def insert(self, rec: Dict[str, Any]) -> None:
        row = dict(rec, detecciones=json.dumps(rec.get("detecciones"), ensure_ascii=False))
        with sqlite3.connect(self.path) as con:
            con.execute(f"insert or replace into {TABLE} ({','.join(COLUMNS)}) values ({','.join('?' * len(COLUMNS))})",
                        [row.get(c) for c in COLUMNS])

    def update(self, rec_id: str, fields: Dict[str, Any]) -> None:
        if not fields:
            return
        with sqlite3.connect(self.path) as con:
            con.execute(f"update {TABLE} set {', '.join(f'{k}=?' for k in fields)} where id=?",
                        list(fields.values()) + [rec_id])

    def get(self, rec_id: str) -> Optional[Dict[str, Any]]:
        with sqlite3.connect(self.path) as con:
            con.row_factory = sqlite3.Row
            row = con.execute(f"select * from {TABLE} where id=?", (rec_id,)).fetchone()
        if not row:
            return None
        rec = dict(row)
        try:
            rec["detecciones"] = json.loads(rec.get("detecciones") or "[]")
        except ValueError:
            pass
        return rec

    def recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        with sqlite3.connect(self.path) as con:
            con.row_factory = sqlite3.Row
            rows = con.execute(f"select * from {TABLE} order by created_at desc limit ?", (limit,)).fetchall()
        return [dict(r) for r in rows]


class SupabaseStore:
    """Tabla `inspecciones` en Supabase mediante la API REST (PostgREST)."""
    name = "Supabase"

    def __init__(self, url: str, key: str, timeout: float = 8.0):
        import httpx  # incluido con gradio
        self.base = url.rstrip("/") + f"/rest/v1/{TABLE}"
        headers = {"apikey": key, "Content-Type": "application/json"}
        if key.startswith("eyJ"):            # clave "anon" heredada (JWT): también va como Bearer
            headers["Authorization"] = f"Bearer {key}"
        self.client = httpx.Client(timeout=timeout, headers=headers)

    def _check(self, resp) -> None:
        if resp.status_code >= 300:
            raise RuntimeError(f"Supabase respondió {resp.status_code}: {resp.text[:200]}")

    def insert(self, rec: Dict[str, Any]) -> None:
        self._check(self.client.post(self.base, json=rec, headers={"Prefer": "return=minimal"}))

    def update(self, rec_id: str, fields: Dict[str, Any]) -> None:
        if fields:
            self._check(self.client.patch(self.base, params={"id": f"eq.{rec_id}"}, json=fields,
                                          headers={"Prefer": "return=minimal"}))

    def get(self, rec_id: str) -> Optional[Dict[str, Any]]:
        resp = self.client.get(self.base, params={"select": "*", "id": f"eq.{rec_id}", "limit": "1"})
        self._check(resp)
        rows = resp.json()
        return rows[0] if rows else None

    def recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        resp = self.client.get(self.base, params={"select": "*", "order": "created_at.desc", "limit": str(limit)})
        self._check(resp)
        return resp.json()


class InspectionRepository:
    """
    Fachada usada por la app: escribe en Supabase si está configurado y, si falla,
    guarda en SQLite para no perder el registro.
    """

    def __init__(self):
        load_env()
        self.local = SQLiteStore()
        self.remote: Optional[SupabaseStore] = None
        self.last_error: Optional[str] = None
        url, key = os.environ.get("SUPABASE_URL"), os.environ.get("SUPABASE_KEY")
        if url and key:
            try:
                self.remote = SupabaseStore(url, key)
                self.remote.recent(1)                     # prueba de conexión
            except Exception as exc:
                self.last_error = str(exc)
                self.remote = None

    @property
    def backend_name(self) -> str:
        return self.remote.name if self.remote else self.local.name

    def _run(self, op: str, *args):
        if self.remote:
            try:
                return getattr(self.remote, op)(*args)
            except Exception as exc:
                self.last_error = str(exc)
        return getattr(self.local, op)(*args)

    def save(self, rec: Dict[str, Any]) -> None:
        self._run("insert", rec)

    def update(self, rec_id: str, fields: Dict[str, Any]) -> None:
        self._run("update", rec_id, fields)

    def recent(self, limit: int = 100) -> List[Dict[str, Any]]:
        return self._run("recent", limit)

    def get(self, rec_id: str) -> Optional[Dict[str, Any]]:
        """Busca un registro por id (si no está en Supabase, lo intenta en el respaldo local)."""
        rec = self._run("get", rec_id)
        return rec if rec else self.local.get(rec_id)

    def export_csv(self, limit: int = 5000) -> str:
        """Exporta los registros más recientes a un CSV temporal y devuelve su ruta."""
        rows = self.recent(limit)
        path = os.path.join(tempfile.gettempdir(), f"reporte_inspecciones_{datetime.now():%Y%m%d_%H%M%S}.csv")
        with open(path, "w", newline="", encoding="utf-8-sig") as fh:   # utf-8-sig: Excel abre bien los acentos
            writer = csv.DictWriter(fh, fieldnames=COLUMNS, extrasaction="ignore")
            writer.writeheader()
            for r in rows:
                r = dict(r)
                if not isinstance(r.get("detecciones"), str):
                    r["detecciones"] = json.dumps(r.get("detecciones"), ensure_ascii=False)
                writer.writerow(r)
        return path


def new_record_id() -> str:
    return str(uuid.uuid4())
