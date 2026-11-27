# RecoSphere (RankForge)

A production-style multi-stage recommender, built end to end from raw data to monitored, A/B-testable
serving. It runs on Amazon Reviews 2023 (`Video_Games`: 814k interactions, 95k users, 25.6k games after
5-core), with a game-streaming storefront on top (**RecoSphere Play**, `web/`).

![RecoSphere Play: home feed for a new user after three onboarding picks](docs/img/app_home.jpg)

<sub>A new user after three onboarding picks; the feed is the real model's output. "Why this?" turns the ranker's
SHAP values into reasons. Covers are the products' own images from the Amazon metadata.</sub>

```
raw .jsonl ─▶ PySpark bronze/silver/gold ─▶ two-tower (ID + MiniLM text) ─▶ FAISS top-200 ┐
                                             recent popularity top-100 ────────────────────┴▶ LightGBM LambdaRank (22 features)
                                                                                                ─▶ 2 new-item slots ─▶ top-10
offline:  pipeline.run (train → evaluate → paired-bootstrap gate → promote) · MLflow · time-travel replay · Airflow DAG
online:   FastAPI + Redis · hot model swap · A/B assignment + exposure/click logs · Prometheus/Grafana
```

## Results (test window Jul 2021 → Sep 2023, 21,653 users)

| Model | Recall@100 | NDCG@10 |
|---|---|---|
| EASE | 0.0444 | 0.0075 |
| Recent popularity | 0.0916 | 0.0102 |
| Two-tower (ID + text) | 0.0975 | 0.0146 |
| **Two-tower + popularity candidates → LightGBM ranker** | **0.1348** | **0.0184** |
| Same, pipeline, 3 seeds | 0.1347 ± 0.0027 | 0.0202 ± 0.0008 |

- 7.7 ms per request on a laptop CPU. Training/serving parity: 300/300 users.
- Paired bootstrap gate: on NDCG@10 the 95% CI is ±5.2%, measured.
- A model goes stale fast: after 90 days it is −11.5% NDCG@10 behind a fresh model, and never retraining
  loses 13.5% vs quarterly retraining (6-window time-travel replay).
- A/B framework with simulated users (91k), real API and logs: removing the new-item slots did not change
  clicks (−0.8%, CI [−6.9%, +5.4%]) but cut new-item exposure 12.4% → 2.6%, so the guardrails rejected it.
  A 5k-user subsample had shown a false "+35%, p = 0.02" (type-M error).

Full write-up with every number, method and incident: **[REPORT.md](REPORT.md)**.

## Platform (beyond the model)

| Layer | What runs | Evidence |
|---|---|---|
| App data (P1) | `app_api/`: FastAPI + SQLAlchemy + Alembic on Postgres (Neon): accounts, revocable sessions, library, plays, "Not interested", admin audit log | e2e on a throwaway database in CI; an engine restart no longer forgets users (the library is replayed, tested by killing the engine between two Playwright phases) |
| Model registry (P2) | `pipeline/storage.py` + `pointer.py`, `serve/model_store.py`: immutable runs + gold snapshots with sha256 manifests on any S3; production pointer updated by compare-and-swap; engines fetch, verify, hot-swap | runs on **AWS S3** (CI: SeaweedFS). The engine served from S3 answered 301/301 users identically to the local model; a corrupted run was refused while the old model kept serving |
| Product | real covers + gallery for 25,611 of 25,612 items, rows filtered to games, "Not interested", A/B arms pinned to the served model | screenshots above and below |

![Game page: real cover, why this game, more like this](docs/img/app_game.jpg)

Design docs: [architecture + gap analysis](docs/platform/ARCHITECTURE.md) · [P1 Postgres](docs/platform/P1_ROADMAP.md) ·
[P2 model registry](docs/platform/P2_ROADMAP.md) · [P3 event bus (design)](docs/platform/P3_EVENT_BUS.md) ·
[DB schema](DB_SCHEMA.md)

## Repository

| Path | What |
|---|---|
| `notebooks/01–06` | research: ingestion, split, two-tower, ANN, ranker, beyond-accuracy |
| `baselines/`, `eval/metrics.py` | baselines; one metric implementation used everywhere |
| `retrieval/two_tower.py`, `ranking/pipeline.py` | model + feature code shared by training and serving (no skew) |
| `pipeline/` | `run.py` (steps), `gate.py` (bootstrap gate, promote, rollback), `tracking.py` (MLflow), `replay.py` (time travel), `storage.py` + `pointer.py` (S3 model registry) |
| `serve/` | FastAPI app, feature store (memory/Redis), hot swap, experiments, `/metrics`, parity check, product API (`product.py`), model source (`model_store.py`: local or S3) |
| `app_api/` | user data service: SQLAlchemy models, Pydantic schemas, services, routers, Alembic migrations (Postgres / Neon) |
| `data/*.py` | data prep + catalog helpers: item types (game/accessory), title families, covers (`item_media.py`) |
| `web/` | **RecoSphere Play**: Next.js game-streaming storefront on the engine (signup + cold start, personalized rows, "Why this?" from SHAP, simulated streaming that updates the feed live, admin with A/B + rollback) ([README](web/README.md)) |
| `ab/` | traffic simulator, statistics (SRM, CUPED, power, peeking, interleaving), analysis report ([docs/AB_TESTING.md](docs/AB_TESTING.md)) |
| `infra/compose/` | `docker-compose.yml` (app, engine, Redis, Prometheus, Grafana) |
| `infra/monitoring/` | Prometheus config, alert rules, Grafana dashboard |
| `infra/airflow/` | Airflow DAG + Windows Task Scheduler notes ([README](infra/airflow/README.md)) |
| `scripts/` | synthetic data, CI smoke test, studies, one-off repairs |
| `tests/`, `.github/workflows/ci.yml` | unit tests + end-to-end smoke test on synthetic data |

## Quick start

```bash
pip install -r requirements.txt
bash scripts/ci_smoke.sh             # whole system on generated synthetic data (~1 min), no downloads

# real data (needs Java for the Spark notebooks 01-02, a GPU helps for the two-tower)
python -m pipeline.run               # train → gate → promote (MLflow: mlflow ui --backend-store-uri sqlite:///mlflow.db)
uvicorn serve.app:app --port 8000    # GET /recommend/<user_id>, /health, /metrics
make up                              # Docker: app :3000 · API :8000 (make up-all adds Grafana :3001, Prometheus :9090; make help)
cd web && npm install && npm run dev # or just the app, against a running engine
```

Docs: [REPORT.md](REPORT.md) · [API reference](docs/API.md) · [pipeline](pipeline/README.md) · [serving](serve/README.md) ·
[A/B testing](docs/AB_TESTING.md) · [monitoring + CI](infra/monitoring/README.md) · [orchestration](infra/airflow/README.md)
