# Handoff: state of RecoSphere (2026-11-28)

Where the project is and what comes next. Read with `CLAUDE.md` (rules and commands) and
`docs/platform/ARCHITECTURE.md` (the plan every phase follows). Every number below is in `REPORT.md` with its method.

## Done
| Area | State | Key numbers / evidence |
|---|---|---|
| Data, baselines, two-tower, FAISS, ranker, re-rank | ✅ notebooks 01–06 | ranker R@100 0.1348, NDCG@10 0.0184 (notebook); pipeline 3 seeds NDCG@10 0.0202 ± 0.0008 |
| Serving | ✅ FastAPI + Redis, parity 300/300, 7.7 ms/request | ~430 RPS per worker (GIL-bound → multi-worker) |
| Pipeline + MLflow + gate + promote/rollback + hot swap | ✅ | gate CI half-width NDCG@10 ±5.2%; hot swap 0 errors under load (synthetic) |
| Time-travel replay | ✅ | 90-day-old model −11.5% NDCG@10 vs fresh |
| A/B framework | ✅ | 91k simulated users: no-slots vs slots −0.8% [−6.9%, +5.4%] → don't ship (guardrails) |
| **P0 foundation** | ✅ 2026-11-14 | `infra/` layout, routers split, Makefile, compose profiles, Playwright e2e |
| **P0.5 items 1–3** | ✅ | game vs accessory serving filter; "Why this?" strength bars; "Fresh on RecoSphere" row |
| **P1 app data on Postgres** (phases A–G) | ✅ | `app_api/` on Neon: accounts, revocable sessions, library, plays, "Not interested", admin audit; library replayed into the engine after a restart; e2e on throwaway DBs in CI |
| **P2 model registry** (phases A–D) | ✅ | S3 registry with manifests + compare-and-swap pointer; engine serves from S3; real history on **AWS S3** `recospherestorage` (ap-southeast-2); local vs registry 301/301 identical |
| Real covers + gallery | ✅ | 25,611 / 25,612 items (`data/item_media.py`) |
| A/B arms follow the served model | ✅ 2026-11-28 | `/health` → `experiment_models` |
| P3 event bus | 📝 design only | `docs/platform/P3_EVENT_BUS.md` |

## How to run (laptop)
See `CLAUDE.md` → Commands. Engine from AWS: load the `S3_*` lines of `.env`, `MODEL_REGISTRY=s3`,
`MODEL_WATCH_SECONDS=60`, then `uvicorn serve.app:app`; app_api on :8100; `cd web; npm run dev`. Use the S3 mode for
BOTH the pipeline and the engine, or their pointers disagree.

## Open work, in the agreed order
1. **Cleanup and docs (P0.5 items 4–6 + P1 phase H)**: README screenshots ✅; edition dedup ✅ (rows and
   "More like this": repeats 30/300 top-20 lists → 0, same-game editions in "More like this" 24/200 pages → 0);
   next: remove SQLite leftovers (`better-sqlite3`, `web/db/migrate.mjs`,
   `check_schema.mjs`; move `001_init.sql` into `app_api/`), ADRs. Docker images: build in CI (Docker does not run on
   the laptop now).
2. **P2 phase E**: two engine replicas from S3 + load + a promotion → both swap, 0 failed requests (measured). Engine
   memory measured once: ~1.4 GB working set, ~2.0 GB private with the A/B arm loaded.
3. **Trailers**: YouTube embed on the game page, video ids found on demand with the YouTube Data API and cached
   (free quota ≈ 100 searches/day). Waiting on a YouTube API key. IGDB was dropped (Twitch 2FA SMS never arrived).
4. **P3 event bus**: decisions in `P3_EVENT_BUS.md` §6 first (broker: Apache Kafka 4 KRaft proposed; lake location;
   outbox timing).

## Owner actions pending
- **Rotate the AWS access key** of `recosphere-registry` (the secret was pasted in a chat) and delete the old one.
- Add a $1 AWS budget alert.
- YouTube Data API key into `.env` (`YOUTUBE_API_KEY`) for trailers.

## Findings to remember
- Neon from India: ~265 ms per round trip; login 2.5 s (open).
- In the IAM console, "Permissions boundary (set)" means one IS set; `AmazonS3FilesFullAccess` is the "S3 Files"
  service and blocks every `s3:*` call.
- Real-stack checks that create users must delete them (`email like 'e2e-%@example.test'`); their requests still land
  in the A/B exposure logs.
- New-item slots are filled only from the ranker's top-100 candidates; a user with no new game there gets 0 new items
  (by design; revisit with P6).

## Open decisions
- Cloud hosting of the app itself (EC2 needs ≥ 4 GB RAM for the engine as measured; not free tier).
- P3 broker and lake location (see the P3 doc).
- Local GPU in Docker for daily training (P5).
