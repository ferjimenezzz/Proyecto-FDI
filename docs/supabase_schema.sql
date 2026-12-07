-- Tabla de bitácora para Supabase (SQL Editor)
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
