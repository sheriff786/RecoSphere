# P3: Event bus and data lake

Status: **design, not built** (2026-11-28). Fixes gap **G3** ("A/B logs are per-process JSONL on local disk: they die
with the container, there is no central place to analyse them, no stream"). It is the foundation of P4 (real-time
popularity, G4) and P5 (daily retraining from what users did, G6): neither can exist while user behaviour only lives
in log files on one machine.

Definition of done (ARCHITECTURE.md §7): **0 lost events across an engine restart, and the A/B report computed from
the lake matches the report computed from today's JSONL files.**

## 1. Where events live today (read from the code, 2026-11-28)

| Fact | Written by | Where | Problem |
|---|---|---|---|
| **Exposure**: user X was shown list L (request_id, experiment, arm, model_run, source, items, n_new, latency_ms) | engine `GET /recommend` (`serve/routers/recommend.py`) | `exposures-<pid>.jsonl` in `EXPOSURE_DIR`, one file per worker | local disk, dies with the container; one file per process |
| **Click / play attributed to a list** (request_id, arm, item_id, action) | engine `POST /feedback` (`serve/routers/events.py`) | `clicks-<pid>.jsonl` | same |
| **Play / history event** (user, item) | engine `POST /event` | only the history cache (memory/Redis) + a Prometheus counter | **not recorded anywhere durable by the engine** |
| **Play session** (start, end, seconds, surface, request_id) | app_api `POST /plays/start`, `/plays/end` | Postgres `play_sessions` + `library` (Neon) | system of record, but no stream: nothing downstream can react |
| **Not interested / like / dislike** | app_api `PUT /feedback/{item}` | Postgres `item_feedback` | same |
| **Library replay after an engine restart** (P1 phase F) | engine `POST /users/{id}/history` | history cache | restores state; it is **not** new behaviour |

`ab/analyze.py` globs the JSONL files and joins exposures to clicks on `request_id`.

## 2. Target flow

```mermaid
flowchart LR
  subgraph online["Online (request path)"]
    W[web] -->|/recommend /feedback /event| E[engine]
    W -->|plays, feedback| A[app_api]
    A --> PG[(Postgres<br/>system of record)]
    A --> OB[(outbox table<br/>same transaction)]
    E -->|sync| H[(history cache<br/>memory / Redis)]
  end
  E -->|async publish<br/>non-blocking| K{{Kafka API broker}}
  E -.->|broker down| SP[(local spool<br/>retried)]
  SP -.-> K
  OB -->|relay| K
  subgraph streams["Topics (key = user_id)"]
    K --> T1[recs.exposures]
    K --> T2[recs.feedback]
    K --> T3[user.events]
  end
  T1 & T2 & T3 --> LS[lake-sink consumer]
  LS --> L[(S3 lake<br/>Parquet by date)]
  L --> AB[ab.analyze]
  L -.->|P5| TR[training pipeline]
  T3 -.->|P4| PW[popularity worker -> Redis]
```

Three speeds, unchanged from ADR-5: the user's own history stays **synchronous** (the next page must reflect the play
just made; this is why plays never go through Kafka before the history cache), everything downstream is
**asynchronous** (seconds), training is **batch** (daily, P5).

### 2.1 One play, end to end

```mermaid
sequenceDiagram
  participant U as Browser
  participant W as web
  participant A as app_api
  participant P as Postgres
  participant E as engine
  participant K as broker
  participant S as lake-sink
  participant L as S3 lake
  U->>W: Play (rid from the list it came from)
  W->>A: POST /plays/start
  A->>P: one transaction: play_sessions + library + outbox(user.events: play_started)
  A-->>W: play_id, first_time
  W->>E: POST /event (history, sync)
  E->>E: history cache updated (next page sees it)
  E--)K: user.events: history_added (async, non-blocking)
  W->>E: POST /feedback action=play (rid)
  E--)K: recs.feedback: play (async)
  Note over A,K: outbox relay publishes play_started, marks the row sent
  K->>S: batches of events
  S->>L: Parquet file, then commit offsets
```

## 3. Topics and events

| Topic | Key | Producer | Events | Consumers |
|---|---|---|---|---|
| `recs.exposures` | user_id | engine | `exposure` (one per served list) | lake-sink, (later) online A/B monitor |
| `recs.feedback` | user_id | engine | `click`, `play` attributed to a `request_id` | lake-sink |
| `user.events` | user_id | engine, app_api (outbox) | `history_added` (engine), `play_started`, `play_ended`, `item_feedback_set`, `item_feedback_cleared`, `library_picks` (app_api) | lake-sink, P4 popularity worker |
| `catalog` (P6) | item_id | admin / catalog loader | `item_added`, `item_changed` | P6 embedding worker |

Key = `user_id`: all of one user's events land in one partition, in order (sessionization, per-user dedup). Locally
3 partitions, retention 7 days (the lake is the long-term copy).

### 3.1 Envelope (every message)

```jsonc
{
  "event_id": "0192f3c4-...-uuid",          // unique per fact; the dedup key everywhere
  "schema_version": 1,
  "type": "exposure",
  "ts": "2026-11-28T10:15:02.123Z",         // event time (when it happened), UTC
  "producer": "engine@host-pid",
  "user_id": "app:4d12...",                  // engine id; never an email or a name
  "request_id": "8f3a...",                   // when the event belongs to a served list
  "payload": { }                             // the type's fields (below)
}
```

Payloads keep today's JSONL fields, so `ab.analyze` can switch sources without changing its logic:
- `exposure`: experiment, arm, forced, model_run, source, k, items[], n_new, latency_ms
- `click` / `play` (recs.feedback): experiment, arm, item_id
- `history_added`: item_id, origin (`event` | `onboarding`); **library replay emits nothing** (it restores state, it
  is not behaviour; replaying it would count every login as new plays)
- `play_started` / `play_ended`: play_id, item_id, client_event_id, surface, seconds (end)
- `item_feedback_set` / `_cleared`: item_id, kind

Schema: JSON + `schema_version` (ARCHITECTURE §9 Q2). A consumer that meets a higher version than it knows stops and
alerts rather than guessing. Revisit Avro/Protobuf + a registry if more than two producers appear.

## 4. Delivery guarantees (the part that is easy to get wrong)

**At-least-once, end to end; duplicates are removed by `event_id`.** Exactly-once across a web request, a broker and
S3 is not achievable without distributed transactions; at-least-once plus idempotent consumers is the standard answer.

| Stage | Failure | What happens |
|---|---|---|
| engine → broker | broker down / slow | the request never waits: publish is async into the producer buffer; on failure the event goes to a local **spool file**, retried in the background; `events_publish_failed_total` + an alert. The user sees nothing. |
| engine → broker | retry after a timeout | idempotent producer (`enable.idempotence=true`, `acks=all`) removes broker-side duplicates of a retry |
| engine crash | events in the producer buffer, not yet sent | **the one window where events can be lost.** Shutdown flushes the buffer; a hard kill can lose what is still in the buffer (up to the linger time). Measured in phase B, stated in the report, not hidden. |
| app_api → broker | DB commit succeeded, publish failed (dual write) | avoided by the **transactional outbox**: the event row is written in the SAME transaction as the play; a relay publishes rows and marks them sent; a crash before "marked" republishes (duplicate, removed by event_id) |
| lake-sink | crash after writing the file, before committing offsets | the batch is read again and the file is written again **under the same name** (`p<partition>-o<first>-<last>.parquet`): an overwrite, not a duplicate |
| lake | the same event twice (producer retry, outbox republish) | readers dedupe by `event_id` (the reader helper does it; a daily compaction job can rewrite partitions deduplicated) |

## 5. The lake

```
s3://<lake bucket>/lake/
  recs.exposures/dt=2026-11-28/hour=10/p0-o1200-o1499.parquet
  recs.feedback/dt=2026-11-28/hour=10/...
  user.events/dt=2026-11-28/...
```
- Partitioned by **event date** (`ts`), not arrival time: late events land in their real day.
- Plain Parquet (ARCHITECTURE §9 Q3); Iceberg only if replays need table time travel.
- One reader helper (`lake/read.py`): reads a date range, dedupes by `event_id`. `ab.analyze --source lake` uses it.
- Same S3 code as the model registry (boto3 + endpoint), under a separate prefix/bucket.

## 6. Decisions needed before phase A

1. **Broker.** Redpanda (the ADR-4 choice: one binary, no ZooKeeper) is, to my knowledge, under the Business Source
   License, not an OSI open-source license, and ships no Windows build. Apache Kafka 4.x (Apache-2.0) runs without
   ZooKeeper (KRaft) and has Windows scripts (needs a JVM). Docker does not run on the laptop today, which rules out
   "just use the container" for now. Proposal: **Apache Kafka 4.x in KRaft mode**, single node locally; CI runs the
   same version as a container; verify the license and version facts in phase A before installing anything.
2. **Lake location.** Local SeaweedFS (free, laptop only) or AWS S3 (`recospherestorage`, costs storage + requests,
   needs the IAM policy extended to a `lake/` prefix). Proposal: SeaweedFS while building and testing, AWS when P5
   (training from the lake) needs it.
3. **app_api outbox in P3 or later.** The engine topics alone meet the done criterion (A/B from the lake). The outbox
   brings plays/feedback from Postgres. Proposal: phase D of P3, so P4's popularity worker has real plays.
4. **Python client:** `confluent-kafka` (librdkafka, Apache-2.0, Windows wheels, idempotent producer).

## 7. Phases (one commit each, CI green, ask before the next)

| | Builds | Done when |
|---|---|---|
| **A** | broker locally (`make kafka-up`), topics script, `events/schema.py` (envelope + validation), CI broker container | an event round-trips; a malformed one is rejected by the schema test |
| **B** | engine producer (`serve/events_bus.py`): async publish of exposures/feedback/history_added, spool on failure, metrics; JSONL kept in parallel | broker stopped -> engine keeps serving, spool fills; broker back -> spool drains, **0 lost** (count by event_id); hard-kill loss window measured |
| **C** | `lake/sink.py` consumer -> Parquet on S3, deterministic file names, offsets after the write; `lake/read.py` with dedup | kill the sink mid-batch -> no loss, no duplicate after dedup |
| **D** | app_api transactional outbox + relay (Alembic migration, `outbox` table) | crash between commit and publish -> event still arrives exactly once after dedup |
| **E** | `ab.analyze --source lake`; simulator run against the full stack | **A/B report from the lake == report from JSONL** (same users, arms, clicks, p-values); then JSONL can be retired |

## 8. Files (planned)

```
events/schema.py           envelope, event types, validation, schema_version
events/topics.py           topic names, partitions, retention; create/verify script
serve/events_bus.py        engine producer: async, idempotent, spool + retry, metrics
lake/sink.py               consumer -> Parquet on S3 (deterministic names, commit after write)
lake/read.py               date-range reader with event_id dedup (ab.analyze, P5 training)
app_api/models/outbox.py   outbox table (+ Alembic revision); services write it in the same transaction
app_api/outbox_relay.py    outbox -> broker relay
ab/analyze.py              --source jsonl|lake
scripts/kafka_local.sh     start the broker on the laptop (KRaft, single node)
tests/test_events_*.py     schema, producer spool, sink idempotency, outbox, lake vs JSONL parity
docs/API.md                no route changes expected; /health and /metrics gain publish/spool/lag fields
```

## 9. What this does not change

- No model, feature or ranking change: the ranker and two-tower are untouched (training from the lake is P5).
- The user's history stays synchronous (ADR-5): no page waits on the broker.
- The JSONL logs keep being written until phase E proves the lake matches them.
