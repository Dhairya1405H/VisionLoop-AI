-- =============================================================================
-- VisionLoop AI — Phase 1 Supabase PostgreSQL & Storage Schema
-- Target Supabase Project: https://ijwzboxhiaqoojxuktbw.supabase.co
--
-- Security model:
--   * Row Level Security (RLS) is enabled on every application table.
--   * No permissive anon or authenticated browser policies are defined.
--   * All application reads/writes must be performed server-side by the
--     FastAPI backend using server-only credentials (never in frontend code).
-- =============================================================================

begin;

-- ---------------------------------------------------------------------------
-- 1. Users (maps 1:1 to StoredUser / UserPublic in backend/auth.py)
-- ---------------------------------------------------------------------------
create table if not exists public.users (
  user_id text primary key,
  username text not null unique,
  display_name text not null,
  role text not null check (role in ('admin', 'reviewer')),
  active boolean not null default true,
  password_hash text not null,
  created_at timestamptz not null default now(),
  created_by text null
);

-- ---------------------------------------------------------------------------
-- 2. Sessions (maps 1:1 to StoredSession in backend/auth.py)
--    Stores SHA-256 token hashes only; never plaintext bearer tokens.
-- ---------------------------------------------------------------------------
create table if not exists public.sessions (
  token_hash text primary key,
  user_id text not null references public.users(user_id) on delete cascade,
  username text not null,
  created_at timestamptz not null default now(),
  expires_at timestamptz not null
);

create index if not exists idx_sessions_user_id
  on public.sessions(user_id);

create index if not exists idx_sessions_expires_at
  on public.sessions(expires_at);

-- ---------------------------------------------------------------------------
-- 3. Uploaded Image Dataset (maps to DatasetRecord + DatasetQuestion[])
-- ---------------------------------------------------------------------------
create table if not exists public.dataset_records (
  image_id uuid primary key,
  idempotency_key uuid null unique,
  image_sha256 text null unique,
  image_filename text not null,
  storage_bucket text not null default 'uploaded-images'
    check (storage_bucket = 'uploaded-images'),
  storage_path text not null unique,
  image_description text not null,
  questions jsonb not null check (jsonb_typeof(questions) = 'array'),
  created_at timestamptz not null default now()
);

create index if not exists idx_dataset_records_created_at
  on public.dataset_records(created_at desc);

-- ---------------------------------------------------------------------------
-- 4. Legacy Per-Image Evaluations (maps to EvaluationResult in backend/main.py)
-- ---------------------------------------------------------------------------
create table if not exists public.dataset_evaluations (
  evaluation_id uuid primary key,
  image_id uuid not null references public.dataset_records(image_id) on delete cascade,
  evaluated_at timestamptz not null default now(),
  overall_accuracy double precision not null check (overall_accuracy >= 0 and overall_accuracy <= 100),
  correct_count integer not null check (correct_count >= 0),
  incorrect_count integer not null check (incorrect_count >= 0),
  category_accuracy jsonb not null check (jsonb_typeof(category_accuracy) = 'array'),
  question_results jsonb not null check (jsonb_typeof(question_results) = 'array'),
  evaluated_model_name text null,
  is_provisional boolean not null default false,
  reference_source text not null default 'verified'
    check (reference_source in ('verified', 'ai_proposed')),
  idempotency_key text null
);

create index if not exists idx_dataset_evaluations_image_time
  on public.dataset_evaluations(image_id, evaluated_at desc);

create unique index if not exists idx_dataset_evaluations_image_idempotency
  on public.dataset_evaluations(image_id, idempotency_key)
  where idempotency_key is not null;

-- ---------------------------------------------------------------------------
-- 5. Synthetic Scenes (both families isolated by dataset_family)
-- ---------------------------------------------------------------------------
create table if not exists public.synthetic_scenes (
  dataset_family text not null
    check (dataset_family in ('industrial_safety', 'road_traffic_safety')),
  batch_id text not null,
  scene_id text not null,
  image_family_name text not null,
  application_scenario text not null,
  scene_type text not null,
  safety_context text not null,
  generation_seed integer not null check (generation_seed >= 0),
  generator_version integer not null check (generator_version >= 1),
  image_filename text not null,
  image_sha256 text not null,
  storage_bucket text not null default 'synthetic-images'
    check (storage_bucket = 'synthetic-images'),
  storage_path text not null unique,
  metadata jsonb not null check (jsonb_typeof(metadata) = 'object'),
  created_at timestamptz not null default now(),
  primary key (dataset_family, batch_id, scene_id)
);

create index if not exists idx_synthetic_scenes_family_created
  on public.synthetic_scenes(dataset_family, created_at desc);

-- ---------------------------------------------------------------------------
-- 6. Synthetic Questions (maps to SyntheticQuestion)
-- ---------------------------------------------------------------------------
create table if not exists public.synthetic_questions (
  dataset_family text not null,
  batch_id text not null,
  scene_id text not null,
  question_id text not null,
  category text not null,
  question text not null check (length(btrim(question)) > 0),
  reference_answer text not null check (length(btrim(reference_answer)) > 0),
  evidence_object_ids jsonb not null check (jsonb_typeof(evidence_object_ids) = 'array'),
  evidence_visibility jsonb not null check (jsonb_typeof(evidence_visibility) = 'array'),
  image_filename text not null,
  image_sha256 text not null,
  generation_seed integer not null check (generation_seed >= 0),
  review_status text not null default 'pending'
    check (review_status in ('pending', 'approved', 'rejected')),
  rejection_reason text null,
  primary key (dataset_family, batch_id, scene_id, question_id),
  foreign key (dataset_family, batch_id, scene_id)
    references public.synthetic_scenes(dataset_family, batch_id, scene_id)
    on delete cascade
);

create index if not exists idx_synthetic_questions_family_status
  on public.synthetic_questions(dataset_family, review_status);

-- ---------------------------------------------------------------------------
-- 7. Append-Only Synthetic Review & Reference-Edit Audit History
--    (maps to SyntheticReferenceReview in backend/synthetic_industrial_safety.py)
-- ---------------------------------------------------------------------------
create table if not exists public.synthetic_review_history (
  id bigint generated always as identity primary key,
  dataset_family text not null,
  batch_id text not null,
  scene_id text not null,
  question_id text not null,
  reviewer_id text not null,
  reviewed_at timestamptz not null default now(),
  decision text not null check (decision in ('approved', 'rejected', 'edited')),
  notes text not null,
  evidence_checked boolean not null default false,
  rejection_reason text null,
  previous_reference_answer text null,
  updated_reference_answer text null,
  foreign key (dataset_family, batch_id, scene_id, question_id)
    references public.synthetic_questions(dataset_family, batch_id, scene_id, question_id)
    on delete restrict
);

create index if not exists idx_synthetic_review_history_lookup
  on public.synthetic_review_history(dataset_family, batch_id, scene_id, question_id, reviewed_at asc, id asc);

create index if not exists idx_synthetic_review_history_family_time
  on public.synthetic_review_history(dataset_family, reviewed_at desc, id desc);

-- Enforce append-only semantics on synthetic_review_history
create or replace function public.prevent_synthetic_review_history_mutation()
returns trigger
language plpgsql
as $$
begin
  raise exception 'synthetic_review_history is append-only; % operations are prohibited.', tg_op
    using errcode = '42501';
end;
$$;

drop trigger if exists trg_prevent_synthetic_review_history_update
  on public.synthetic_review_history;
create trigger trg_prevent_synthetic_review_history_update
  before update on public.synthetic_review_history
  for each row
  execute function public.prevent_synthetic_review_history_mutation();

drop trigger if exists trg_prevent_synthetic_review_history_delete
  on public.synthetic_review_history;
create trigger trg_prevent_synthetic_review_history_delete
  before delete on public.synthetic_review_history
  for each row
  execute function public.prevent_synthetic_review_history_mutation();

-- ---------------------------------------------------------------------------
-- 8. Synthetic Evaluation Runs (maps to SyntheticEvaluationRun)
-- ---------------------------------------------------------------------------
create table if not exists public.synthetic_evaluation_runs (
  run_id text primary key,
  created_at timestamptz not null default now(),
  dataset_family text not null
    check (dataset_family in ('industrial_safety', 'road_traffic_safety')),
  configuration jsonb not null check (jsonb_typeof(configuration) = 'object'),
  semantic_judging_status text not null
    check (semantic_judging_status in ('completed', 'skipped', 'unavailable', 'error')),
  semantic_judging_note text not null,
  model_summaries jsonb not null check (jsonb_typeof(model_summaries) = 'array'),
  question_comparisons jsonb not null check (jsonb_typeof(question_comparisons) = 'array')
);

create index if not exists idx_synthetic_evaluation_runs_family_created
  on public.synthetic_evaluation_runs(dataset_family, created_at desc);

-- ---------------------------------------------------------------------------
-- 9. Saved Benchmark Reports (visionloop_benchmark_report & comparison)
-- ---------------------------------------------------------------------------
create table if not exists public.benchmark_reports (
  report_key text primary key,
  payload jsonb not null,
  updated_at timestamptz not null default now()
);

-- ---------------------------------------------------------------------------
-- Row Level Security (RLS) & Privileges
--   * Enable RLS on all 9 tables with zero permissive anon/authenticated policies.
--   * Revoke direct table privileges from anon and authenticated roles.
-- ---------------------------------------------------------------------------
alter table public.users enable row level security;
alter table public.sessions enable row level security;
alter table public.dataset_records enable row level security;
alter table public.dataset_evaluations enable row level security;
alter table public.synthetic_scenes enable row level security;
alter table public.synthetic_questions enable row level security;
alter table public.synthetic_review_history enable row level security;
alter table public.synthetic_evaluation_runs enable row level security;
alter table public.benchmark_reports enable row level security;

revoke all on table
  public.users,
  public.sessions,
  public.dataset_records,
  public.dataset_evaluations,
  public.synthetic_scenes,
  public.synthetic_questions,
  public.synthetic_review_history,
  public.synthetic_evaluation_runs,
  public.benchmark_reports
from anon, authenticated;

-- ---------------------------------------------------------------------------
-- Private Supabase Storage Buckets (synthetic-images & uploaded-images)
--   * Both buckets are private (public = false) so FastAPI continues to
--     enforce authentication and RBAC before streaming image bytes.
--   * If running in an environment where storage.buckets is managed via the
--     Supabase Dashboard instead of SQL, create:
--       1. Bucket ID: synthetic-images | Public: false | Limit: 10 MiB | MIME: image/png
--       2. Bucket ID: uploaded-images  | Public: false | Limit: 10 MiB | MIME: image/jpeg, image/png, image/webp
-- ---------------------------------------------------------------------------
insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values
  (
    'synthetic-images',
    'synthetic-images',
    false,
    10485760,
    array['image/png']
  ),
  (
    'uploaded-images',
    'uploaded-images',
    false,
    10485760,
    array['image/jpeg', 'image/png', 'image/webp']
  )
on conflict (id) do update
set
  public = excluded.public,
  file_size_limit = excluded.file_size_limit,
  allowed_mime_types = excluded.allowed_mime_types;

commit;
