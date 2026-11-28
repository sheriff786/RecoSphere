# RecoSphere Platform: Architecture and Productionization Plan

**Status:** design v2 (2026-11-28): P0, P1, P2 A–D built; P3 event bus designed ([P3_EVENT_BUS.md](P3_EVENT_BUS.md)),
not built · **Scope:** RecoSphere Play (web) + RecoSphere engine + data/ML pipeline
*v2 changes:* MinIO → SeaweedFS locally + AWS S3 (MinIO community is archived), Redpanda → Apache Kafka 4 KRaft (Redpanda
is source-available, not open source), the event flow of the whole system (§4.1), the app_api outbox. The PNG diagrams
below are from v1; where they differ, the text and the mermaid diagrams are authoritative.
**Principle:** *local mirrors production.* We build and run everything locally first, using the same
container images, the same protocols (Postgres, S3 API, Kafka API, OpenTelemetry), and only swap the
backing service per environment. Going to the cloud should be a configuration change, not a rewrite.

---

## 1. What exists today (as built)

![As built](img/01_as_built.png)

| Component | v1 (2026-11-14) | Today (2026-11-28) | Fine for |
|---|---|---|---|
| `web/` Next.js | SQLite file, 1 process | stateless; user data through `app_api/` (FastAPI + SQLAlchemy + Alembic) on **Postgres (Neon)** | ✅ many web replicas |
| `serve/` engine | FastAPI, N workers, Redis or in-memory store | same; the user history is a cache of Postgres `library` (replayed after a restart) | one machine per replica |
| Models | `models/<cat>/runs/*` + `production.json` on **local disk** | **S3 model registry** (SeaweedFS locally, AWS S3 `recospherestorage`): immutable runs, sha256 manifests, compare-and-swap pointer | ✅ any number of engines (2-replica load test still open, P2 E) |
| A/B data | `exposures-<pid>.jsonl`, `clicks-<pid>.jsonl` on **local disk** | unchanged | offline analysis (**P3**) |
| User events (plays, history) | engine memory + SQLite | Postgres rows (plays, library, feedback); the engine's `/event` is not recorded durably | no stream (**P3**) |
| Training | `python -m pipeline.run` on a laptop GPU, MLflow in **SQLite** | same, but publishes + promotes through the registry | one person (**P5**) |
| Data | `data/gold/*.parquet`, a **2023 snapshot**; the engine clock is frozen at the start of the test window | unchanged | offline research (**P4/P5**) |
| Monitoring | Prometheus + Grafana + 6 alerts | unchanged | ✅ production-shaped |

In v1 the red boxes of the diagram were state on one disk. P1 and P2 moved the app data and the models off it; the
behaviour data (exposures, clicks, plays as a stream) is what P3 moves.

## 2. Gap analysis: what breaks in production

Ordered by how early it hurts.

| # | Gap | What breaks | Severity |
|---|---|---|---|
| G1 | Models on local disk | A second engine host has no models; promotion means copying files by hand | blocker · ✅ fixed by P2 |
| G2 | App DB is SQLite | Two web replicas means two different user tables | blocker · ✅ fixed by P1 |
| G3 | A/B logs are per-process JSONL on local disk | Logs die with the container; no central place to analyse; no stream | blocker · designed (P3) |
| G4 | Frozen clock + static item state | Popularity, "new", and recency features never move; the catalog never grows | blocker for a live product |
| G5 | The feature store is bootstrapped by the API at startup (loads all users from parquet) | Startup time grows with users; at millions of users the API should not own data loading | high |
| G6 | Training runs on a laptop and reads a local snapshot | Training does not see what users did yesterday, so the replay's "retrain often" finding cannot be acted on | high |
| G7 | No gateway | No TLS, no rate limits, the engine is reachable directly | high |
| G8 | No tracing, unstructured logs | A slow request cannot be followed web → engine → Redis | medium |
| G9 | Secrets in `.env` files, a seeded admin password | Fine locally, unacceptable anywhere else | medium (prod only) |
| G10 | New games need a full retrain to be embedded | A game launched today has no embedding until the next pipeline run | medium |

## 3. Target architecture (local, production-shaped)

![Local target](img/02_local_target.png)

| Service | Role | Local | Production (AWS) | Production (GCP) |
|---|---|---|---|---|
| gateway | TLS, routing, rate limits, admin-only routes | Traefik | CloudFront + WAF + ALB | Cloud CDN + Cloud Armor + LB |
| web | product UI, accounts, sessions | container ×2 | EKS Deployment (HPA) | GKE Deployment |
| engine | recommend, explain, catalog, event intake | container ×2 | EKS Deployment (HPA on RPS/p95) | GKE |
| app DB | accounts, plays, sessions, outbox | Postgres (today: Neon, managed; CI: Postgres 16 container) | RDS Postgres | Cloud SQL |
| online feature store | user history, item popularity windows | Redis | ElastiCache | Memorystore |
| event bus | exposures, feedback, user events, catalog | Apache Kafka 4 (KRaft, single node; WSL2 Linux or a container) | MSK | Pub/Sub (or Confluent) |
| stream-workers | lake sink (P3), popularity windows (P4), new-game embedding (P6) | containers / processes | EKS Deployments | GKE |
| object storage | model registry (built) + data lake | SeaweedFS (S3 API); the registry also runs on AWS S3 today | S3 | GCS |
| training | `pipeline.run` as a job | container (GPU if available) | EKS Job on a GPU spot node pool | GKE Job / Vertex custom job |
| orchestration | daily train → gate → promote; backfills | Airflow (self-hosted) | Airflow on EKS (or MWAA) | Airflow on GKE (or Composer) |
| experiment tracking | runs, params, metrics | MLflow server (Postgres + S3) | MLflow on EKS (RDS + S3) | MLflow on GKE |
| observability | metrics, traces, logs | Prometheus, Tempo, Loki, Grafana via an OTel collector | same stack (kube-prometheus-stack) | same |
| secrets | credentials, tokens | `.env` (dev only) | Secrets Manager | Secret Manager |
| CI/CD | test, build, deploy | GitHub Actions | Actions → ECR → Argo CD | Actions → Artifact Registry → Argo CD |

**Why self-hosted versions (Airflow, MLflow, Prometheus stack) and not managed ones?** The same Helm charts
run on a laptop (kind) and in the cloud, there is no lock-in, and every piece is something we understand
and can debug. Managed alternatives are listed so the trade-off is visible: less ops work in exchange for
cost and less control.

## 4. The core loop: from a play to a better model

![Event loop](img/04_event_loop.png)

Two speeds, on purpose:

| Path | Latency | What it carries | Consistency |
|---|---|---|---|
| **Synchronous** (web → engine → Redis) | ms | the user's own history (the play just made) | read-your-writes: the next home page already reflects it |
| **Asynchronous** (engine → Kafka → stream-worker) | seconds | item popularity, the lake, new-game embeddings | eventual; at-least-once delivery, deduplicated by `event_id` |
| **Batch** (lake → Airflow → pipeline) | daily | model weights | gated: the paired bootstrap gate decides, and a hot swap deploys |

*Design note (caught while drawing the sequence):* the first draft routed plays through Kafka before they
reached Redis. A user who plays a game and goes straight back home would then see a stale feed: the one
behaviour the app demo depends on. History writes stay synchronous; Kafka is for everything downstream.

### 4.1 The event flow of the whole system (P3 builds the bus; P4–P6 are its consumers)

```mermaid
flowchart LR
  subgraph req["Request path (synchronous)"]
    B[browser] --> W[web]
    W -->|recommend, explain| E[engine]
    W -->|plays, feedback, picks| A[app_api]
    A --> PG[(Postgres<br/>system of record<br/>+ outbox table)]
    E -->|history, read-your-writes| R[(Redis / memory)]
  end
  E -->|"recs.exposures · recs.feedback · user.events<br/>(async, never blocks a request)"| K{{Kafka}}
  PG -->|outbox relay: play_started/ended,<br/>item_feedback, library_picks| K
  ADM[admin / catalog loader] -.->|P6: catalog| K
  K --> LS[lake-sink P3]
  LS --> L[(S3 lake<br/>Parquet by event date)]
  L --> AB[ab.analyze P3]
  L --> TR[daily training P5<br/>Airflow → gate → registry]
  TR --> REG[(S3 model registry)]
  REG -->|hot swap| E
  K --> PW[popularity worker P4]
  PW -->|trending windows| R
  K -.-> EW[embedding worker P6]
  EW -.->|index delta| E
```

| Event | Producer | Topic | Consumed by | Phase |
|---|---|---|---|---|
| a list was shown (exposure) | engine | `recs.exposures` | lake → A/B analysis; P5 training (impressions as negatives) | P3 |
| click / play on a list item | engine | `recs.feedback` | lake → A/B analysis | P3 |
| history grew (play, onboarding pick) | engine | `user.events` | P4 popularity worker; lake | P3 / P4 |
| play started/ended, not interested, picks | app_api via the **outbox** | `user.events` | lake → P5 training labels; P4 | P3 phase D |
| new game in the catalog | admin / catalog loader | `catalog` | P6 embedding worker | P6 |
| library replay after an engine restart | (none) | **no event** | it restores state; emitting it would count every login as new plays | rule |

The loop this closes: a play today → the lake tonight → a candidate model tomorrow morning → the paired-bootstrap
gate → the registry pointer → every engine swaps. Today that loop stops at the first arrow.

## 5. Production target (AWS)

![Production AWS](img/03_prod_aws.png)

## 6. Architecture decisions (ADRs)

**ADR-1: Local mirrors production.** Each environment runs the same images; only connection strings differ
(12-factor config). *Trade-off:* local runs more containers (~12) than a pure dev setup needs. Mitigated
with compose profiles (`core`, `stream`, `ml`, `obs`).

**ADR-2: Postgres for the app DB.** Multiple web replicas, real migrations, row locking for sessions/plays.
*Trade-off:* one more service locally; SQLite stays possible for quick UI work via `DATABASE_URL`.

**ADR-3: Object storage is the model registry.** A run is an immutable prefix `models/<cat>/runs/<run_id>/`.
Production is a small versioned pointer object `models/<cat>/production.json`, holding the run id, a
monotonically increasing version, and a checksum. Engines poll the pointer, download the run to a local
cache, verify the checksum, smoke-test it, then swap (the 7d logic, unchanged). *Why not the MLflow Model
Registry?* Our "model" is 7 files across two frameworks plus a FAISS index, and the gate and rollback
semantics already exist. MLflow stays the experiment tracker. *Trade-off:* we own the pointer semantics
(already tested, including the replay incident's guard).
*As built (P2):* SeaweedFS locally and in CI (MinIO's community edition is archived), AWS S3 for the real history.
The gold snapshot travels with each run under its own content hash, and the pointer moves by compare-and-swap
(`If-Match`, HTTP 412 on a concurrent promotion). Details: [P2_ROADMAP.md](P2_ROADMAP.md).

**ADR-4: Kafka API event bus (v2: Apache Kafka 4 instead of Redpanda).** Topics: `recs.exposures`,
`recs.feedback`, `user.events`, `catalog`, keyed by `user_id` (per-user order). Every message carries `event_id`,
`schema_version`, `type`, event-time `ts`, `user_id`, `request_id` where it applies. *Why a bus instead of the
engine writing to the lake directly?* Decoupling (the engine never waits on S3), replay (rebuild any consumer from
the log), several consumers of one fact (lake, popularity, analytics). *Trade-off:* at-least-once delivery means
consumers must be idempotent: readers dedupe on `event_id`, the lake sink writes deterministic file names.
*Why not Redpanda (v1):* its license is source-available, not OSI open source, and it ships no Windows build; Apache
Kafka 4.x is Apache-2.0 and runs without ZooKeeper (KRaft). Both speak the Kafka API, so MSK stays the cloud target.
Full design and failure table: [P3_EVENT_BUS.md](P3_EVENT_BUS.md).

**ADR-5: Synchronous history writes, asynchronous everything else.** See §4. *Trade-off:* the engine does
two writes per play (Redis, then Kafka). If the Kafka publish fails, the user experience is unaffected;
the event goes to a local retry buffer and a `events_publish_failed_total` counter, with an alert.

**ADR-6: Real time instead of a frozen clock.** `t_ref = now()`. Item popularity windows (30/90/365 days,
trend) move out of the API's startup and into Redis, maintained by the stream-worker from the `events`
topic and reconciled nightly from the lake. User-recency features use real timestamps. *Risk:*
training/serving skew in time features. *Mitigation:* the pipeline computes the same features "as of" each
training cutoff from the lake. The parity test grows a "time" case.

**ADR-7: The pipeline owns the feature store bootstrap, not the API.** A batch step writes user histories
and item state into Redis (versioned key prefix + atomic switch). The API only reads and appends. Fixes
G5.

**ADR-8: New games without retraining.** A `catalog` message (new game) → the stream-worker computes the
MiniLM text embedding → runs the item tower in content-only mode (the ID embedding is zero, exactly how
cold items are served today) → adds the vector to the live index (Flat supports `add`) → publishes an
`index_delta`. Engines apply deltas between full model swaps. This turns the "46% of demand is new
items" finding into a same-day capability.

**ADR-9: Gateway in front, engine private.** Only Traefik/ALB is exposed. The engine and Redis sit on an
internal network. Admin routes need a role claim. Rate limits per IP and per user on login and `/api/*`.

**ADR-10: OpenTelemetry everywhere.** One trace id from the browser request through web → engine → Redis
and Kafka produce. Grafana links Prometheus exemplars to Tempo traces. JSON logs to Loki carry the trace
id.

**ADR-11: Kubernetes last, not first.** Compose until the system is functionally complete. Then Helm
charts run on kind locally, and the same charts deploy to EKS. *Trade-off:* the compose files and charts
have to be kept in sync for a while; worth it because debugging stays easy while features are added.

**ADR-12: Postgres facts reach the bus through a transactional outbox.** Plays, "Not interested" and onboarding
picks are committed in Postgres by app_api. Publishing them to Kafka after the commit is a dual write: a crash in
between loses the event, publishing first can announce a play that was rolled back. Instead the service writes an
`outbox` row in the SAME transaction, and a relay publishes unsent rows and marks them sent (a crash before "marked"
republishes; duplicates are removed by `event_id`). *Trade-off:* one more table and process; events from app_api are
seconds late, which nothing downstream needs faster.

**ADR-13: State restores are not events.** The library replay into the engine after a restart (P1 phase F)
rebuilds a cache from Postgres. It emits nothing; only new behaviour does. Otherwise the lake would count every
login as a burst of plays and P5 would train on them.

## 7. Build plan: local first

Each phase ends with a demo and an automated check. Nothing moves to the next phase on "it works on my
machine".

| Phase | Status | Builds | Fixes | Definition of done |
|---|---|---|---|---|
| **P0 Foundation** | ✅ | repo layout (`services/`, `infra/`), compose profiles, `Makefile`, `.env` templates, push `web/` | — | `make up` starts the current system; CI green on GitHub |
| **P1 Postgres** ([roadmap](P1_ROADMAP.md)) | ✅ A–G (H cleanup open) | `app_api/` on Postgres (Neon) with Alembic migrations; revocable sessions; library replay into the engine | G2 | e2e on a throwaway database; an engine restart no longer forgets users |
| **P2 Model registry on S3** ([roadmap](P2_ROADMAP.md)) | ✅ A–D (E open) | pipeline publishes runs + a compare-and-swap pointer to S3 (SeaweedFS / AWS); engine pulls, verifies, caches, swaps | G1 | promote on one machine → two engine replicas swap with 0 failed requests under load (**E, open**) |
| **P3 Event bus** ([design](P3_EVENT_BUS.md)) | 📝 designed | Apache Kafka 4 (KRaft); engine publishes exposures/feedback/user events with `event_id` (+ spool); app_api outbox; lake sink → Parquet (by event date) on S3; `ab.analyze` reads the lake | G3 | 0 lost events across an engine restart; A/B report from the lake matches the JSONL report |
| **P4 Real time** | — | real clock; popularity windows in Redis from `user.events`; feature store bootstrap moves to the pipeline | G4, G5 | play a game 50× from simulated users → it climbs "Trending" within a minute; parity test incl. time |
| **P5 Daily retraining** | — | pipeline reads the lake (plays, exposures as negatives); Airflow + MLflow server (Postgres + S3) in compose; replay runs as a backfill | G6 | Airflow run trains on yesterday's simulated plays → gate → promote → engines swap |
| **P6 New games same day** | — | `catalog` topic → embed → index delta → engines | G10 | add a new game via the admin UI → it appears in "Fresh" and in relevant users' candidates without a retrain |
| **P7 Gateway + security** | — | Traefik (local TLS), rate limits, internal networks (engine, Kafka private), role-based admin, secrets via env/files | G7, G9 | engine unreachable from the host network; login brute-force gets rate limited |
| **P8 Observability** | — | OTel SDKs in web/engine/workers, collector, Tempo, Loki, trace-linked dashboards; consumer lag + spool alerts | G8 | one click from a slow-request alert to its trace |
| **P9 Kubernetes (kind) + Helm** | — | charts for every service, HPA, PodDisruptionBudgets, readiness = smoke test | — | `helm install` on kind; rolling engine upgrade with 0 errors |
| **P10 Cloud (later)** | — | Terraform for VPC/EKS/RDS/ElastiCache/MSK/S3, Argo CD | — | same charts on EKS; staging environment |

**Recommended order of work:** P0 → P1 → P2 → P3 → P4. That is the minimum for "a real, multi-instance,
live-updating platform". P5–P8 make it operable. P9–P10 make it deployable anywhere. P3 is the hinge: P4, P5 and P6
are consumers of the bus (§4.1) and cannot start before it.

## 8. Non-functional targets (local load test, then cloud)

| | Target | Measured today |
|---|---|---|
| Home page (all rows, server-side) | p95 < 300 ms | ~50–70 ms of engine calls on synthetic data (not yet on real data) |
| `/recommend` | p95 < 50 ms per engine replica under load | 7.7 ms single request; ~430 RPS per worker at p95 32 ms (real data, laptop) |
| Play → visible in the feed | next page load (synchronous) | ✅ (e2e) |
| Play → popularity / trending | < 60 s | not built (P4) |
| Model promotion → all replicas | < 60 s, 0 failed requests | ~2 s, 0 errors (synthetic, 2 workers); real model from the S3 registry, one engine: 2.6 s reload-to-swap, 9,056 requests across it all 200 (one client; 2 replicas = P2 E) |
| Event loss | 0 (at-least-once + dedup) | logs are lost with the container today (P3) |
| Availability | engine down → app still renders popular rows | partly: the engine falls back on errors, but the app shows an error if the engine is unreachable (fix in P1: cached fallback) |

## 9. Open questions (to decide before the phase that needs them)

1. **Cloud:** AWS (the original plan, S3/PySpark) or GCP? The design is portable; it only matters at P10.
2. **Schema registry** for Kafka (Avro/Protobuf) or JSON + `schema_version`? Proposal: JSON + version for
   P3, revisit if more than 2 producers appear.
3. **Lake table format:** plain Parquet partitions (simple) or Iceberg (time travel, compaction)? Proposal:
   Parquet in P3, Iceberg only if the replay needs table time travel.
4. **Where Kafka runs on the laptop:** WSL2 Ubuntu (Linux, the supported path; disk on E:, memory capped with
   `.wslconfig`), native Windows (starts, but known file-locking problems), or Docker Desktop again (its disk on E:
   and capped memory, since a full C: drive broke it before). Proposal: WSL2 Ubuntu.
5. **Lake location:** SeaweedFS while building P3; AWS S3 when P5 trains from it (needs the IAM policy extended to a
   `lake/` prefix).
6. **GPU for daily training** locally: the laptop GPU via Docker (`--gpus all`, needs WSL2 + NVIDIA
   Container Toolkit) or CPU in containers with fewer epochs?
