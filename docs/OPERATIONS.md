# BanditDB Operations Reference

Configuration, metrics, and alerting. Companion to [HA_RUNBOOK.md](HA_RUNBOOK.md)
(failure modes and recovery) and [PRODUCTION_STAGE1.md](PRODUCTION_STAGE1.md)
(measured limits and the SLA those limits support).

---

## Environment variables

Every variable the binary reads. Defaults are what you get with the variable unset.

### Core

| Variable | Default | Notes |
|---|---|---|
| `DATA_DIR` | `.` | WAL, checkpoints, `neural/`, `exports/`. An exclusive `flock` is taken on it — a second process refuses to start. |
| `PORT` | `8080` | |
| `LOG_FORMAT` | text | `json` for structured logging. |
| `RUST_LOG` | `info` | |

### Authentication and access

| Variable | Default | Notes |
|---|---|---|
| `BANDITDB_API_KEYS` | *(none)* | `key=role` or `key=role:tenant`, semicolon-separated. Roles: `admin`, `writer`, `reader`. |
| `BANDITDB_API_KEY` | *(none)* | Legacy single admin key. |
| `BANDITDB_REQUIRE_AUTH` | `false` | **Set `true` in production.** With no keys configured every caller is granted admin; this makes that fatal at startup instead of a log line. |
| `BANDITDB_TENANT_MODE` | `false` | Namespaces campaigns per tenant. Logical isolation, not a hard security boundary — see the SLA caveat. |
| `BANDITDB_CORS_ORIGINS` | *(deny all)* | Comma-separated allow-list. `*` permits any origin; avoid it if keys ever reach client-side code. |
| `BANDITDB_METRICS_KEY` | unset | Opens the operator view of `/metrics` and nothing else — no campaign, export or admin route. Use it for dashboards and scrapers instead of a no-tenant API key, which would also read every tenant's campaigns. At least 32 characters; a shorter value is ignored. |
| `BANDITDB_METRICS_PUBLIC` | `false` | `/metrics` names campaigns and arms, so it requires a key by default. When `true`, requests without a key get process health only — no campaign or arm series. |
| `BANDITDB_RATE_LIMIT_PER_SEC` | `1000` | Per-key limit. **Raise this for load tests and bulk ingest** — the default will silently fail a benchmark loop with 429s. |
| `BANDITDB_AUDIT_LOG` | *(disabled)* | Path to a JSONL audit file for write-path events. |

### Durability

| Variable | Default | Notes |
|---|---|---|
| `BANDITDB_FSYNC_INTERVAL_MS` | `200` | Group-commit window. **Measured to have almost no effect** across 0–1000 ms, because the writer also syncs whenever it goes idle. Not a useful tuning lever; leave it. |
| `BANDITDB_CHECKPOINT_INTERVAL` | *(disabled)* | Auto-checkpoint after N rewards. Controls WAL size and replay time — **not** durability. |
| `BANDITDB_MAX_WAL_SIZE_MB` | `128` | Auto-checkpoint when the WAL exceeds this. `0` disables the size trigger. |
| `BANDITDB_TS_PROPENSITY_SAMPLES` | `1024` | Posterior draws per prediction used to estimate Thompson Sampling propensities. Standard error of an estimate `p` is `sqrt(p(1-p)/N)`; cost is about 10 ns per draw per arm. |
| `BANDITDB_WAL_FORMAT` | `json` | `msgpack` for a 3–5× smaller WAL. Safe to change on an existing data directory: the current WAL keeps its format until the next checkpoint rotates it into the new one. |
| `BANDITDB_REWARD_TTL_SECS` | `86400` | How long a prediction stays matchable. |
| `BANDITDB_EXPORT_UNREWARDED` | *(off)* | `1` also exports decisions whose reward never arrived, with `reward` and `rewarded_at` null and `reward_status` `expired` (older than `BANDITDB_REWARD_TTL_SECS`) or `evicted` (pending cache full). Each one adds a WAL record carrying the prediction. Off by default because the null rows change results for readers averaging `reward`. Best effort: a record that finds the WAL channel full is lost. |
| `BANDITDB_EXPORT_RETAIN_SHARDS` | `50` | Parquet shards kept per campaign. `0` keeps everything — `exports/` then grows until the volume fills, which stops checkpointing. Tenant campaigns' shards are in `exports/{tenant}/`; others in `exports/`. |
| `BANDITDB_ALLOW_CORRUPT_CHECKPOINT` | `false` | Escape hatch. Normally a corrupt checkpoint with no usable `checkpoint.prev`, or a fallback whose `wal_segment.N` is missing, stops startup; `true` starts anyway (empty, or with the gap) and **accepts the data loss**. |
| `BANDITDB_SKIP_DATA_DIR_LOCK` | `false` | Bypasses the single-writer lock. For read-only forensics on a copied data directory. **Never for serving** — two writers corrupt the WAL silently. |

### Limits

| Variable | Default | Notes |
|---|---|---|
| `BANDITDB_MAX_ARMS` | `1000` | Per campaign. |
| `BANDITDB_MAX_FEATURE_DIM` | `4096` | Also caps context length at predict time. |
| `BANDITDB_MAX_CAMPAIGN_BYTES` | `0` (unlimited) | Largest estimated footprint of one campaign, checked at creation and on every added arm. **Set it in production**: at d=4096 each LinUCB arm reserves 128 MiB, so unlimited lets one request exhaust the machine. `deploy/setup-vm.sh` sets 2 GiB. |
| `BANDITDB_MAX_TOTAL_CAMPAIGN_BYTES` | half the memory the process may use (cgroup limit, else RAM; unlimited off Linux) | Ceiling on the estimated memory of **all** campaigns together, checked at creation and on every added arm. Recovery never refuses: an instance over the ceiling restarts normally and admits nothing new until campaigns are deleted. `0` disables it. |
| `BANDITDB_MAX_CONTEXT_MAGNITUDE` | `1e6` | Rejects values that would overflow the rank-one update. Finiteness is not enough: `1e155` and above squares to infinity, and the resulting NaN persists into the checkpoint. |
| `BANDITDB_MAX_PENDING_INTERACTIONS` | `100000` | Predictions awaiting a reward. ~1 KB each at `context_dim=64`, so the default is ≈70–130 MB. Eviction permanently breaks matching for that prediction. |
| `BANDITDB_MAX_PENDING_BYTES` | `536870912` (512 MiB) | Byte budget for the same cache, which binds first for wide contexts: an entry at d=4096 carries a 32 KB context, so 512 MiB holds ~16k of them. Pending interactions are also written into every checkpoint, so this bounds checkpoint size too. |

Campaign count is **not** capped — an admin key can create campaigns until memory runs out.

### Neural builds only

| Variable | Default | Notes |
|---|---|---|
| `BANDITDB_DEVICE` | auto | `cpu`, `cuda`, `cuda:N`, `metal`. Auto-detects CUDA → Metal → CPU. |
| `BANDITDB_RETRAIN_POLL_SECS` | `2` | Background retrain cadence. `0` falls back to retraining only at checkpoint. |
| `BANDITDB_NEURAL_BUFFER_CAP` | `50000` | Replay buffer entries per campaign. |
| `BANDITDB_NEURAL_BATCH_SIZE` | `4000` | Minibatch drawn per retrain, which decouples per-step cost from buffer size. |

---

## Metrics

`GET /metrics`, Prometheus text format. Requires a reader key unless
`BANDITDB_METRICS_PUBLIC=true`. What it returns depends on the key:

| Caller | Sees |
|---|---|
| `BANDITDB_METRICS_KEY` | Everything. **Scrape with this**: it opens no other route. |
| Operator key (bound to no tenant) | Everything. |
| Tenant key | That tenant's campaign and arm series only, labelled without the tenant prefix. No process-wide series. |
| No key (public mode only) | Process-wide series only — no campaign or arm labels. |

### Health and durability

| Metric | Type | Meaning |
|---|---|---|
| `banditdb_wal_healthy` | gauge | `1` healthy, `0` the WAL writer hit an unrecoverable I/O error. At `0` all writes are rejected and `/health` returns 503. |
| `banditdb_wal_channel_available` | gauge | Free slots in the WAL queue. Sustained near zero means the writer cannot keep up. |
| `banditdb_wal_fsync_total` | counter | Group-commit fsyncs. Compare against reward rate to see how effectively the commit window is batching. |
| `banditdb_wal_dropped_total` | counter | **Prediction records discarded** because the writer fell behind. Predictions are best-effort, so the request still succeeded. Its reward still matches and is durable (the reward record carries the prediction), but if the process restarts before the next checkpoint the prediction is gone and its reward gets a 404. |

### Interaction cache

| Metric | Type | Meaning |
|---|---|---|
| `banditdb_interactions_pending` | gauge | Predictions awaiting a reward. Approaching `BANDITDB_MAX_PENDING_INTERACTIONS` means evictions are imminent. |
| `banditdb_interactions_pending_bytes` | gauge | Estimated memory held by pending interactions. Approaching `BANDITDB_MAX_PENDING_BYTES` means evictions are imminent. |
| `banditdb_campaign_bytes_reserved` | gauge | Memory all campaigns reserve, as admission control counts it. |
| `banditdb_campaign_bytes_limit` | gauge | The process-wide ceiling (`0` = unlimited). New campaigns and arms are refused once reserved would pass it. |
| `banditdb_interactions_evicted_total` | counter | Pending interactions dropped at the capacity limit. **Each one permanently breaks reward matching for that prediction.** |

### Campaigns and arms

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `banditdb_campaigns_active` | gauge | | Non-archived campaigns. |
| `banditdb_campaigns_archived` | gauge | | |
| `banditdb_arm_predictions_total` | counter | `campaign`, `arm` | Traffic per arm. Flat distribution means no learning; total collapse to one arm means either convergence or entropy collapse — `/campaign/:id/diagnostics` distinguishes them. |
| `banditdb_arm_rewards_total` | counter | `campaign`, `arm` | |
| `banditdb_tournament_traffic_bps` | gauge | `campaign` | Progressive challenger share, basis points (1000 = 10%). |

### HTTP

| Metric | Type | Labels | Meaning |
|---|---|---|---|
| `banditdb_http_requests_total` | counter | `endpoint`, `status` | `status` is `2xx`/`4xx`/`5xx`. |
| `banditdb_http_request_duration_seconds` | histogram | `endpoint` | Buckets 0.5 ms → 1 s. |

---

## Alerting

Ordered by how much a firing alert should worry you.

| Alert | Condition | Why it matters |
|---|---|---|
| **WAL writer down** | `banditdb_wal_healthy == 0` | All writes rejected. The database is read-only until restarted. |
| **Reward matching breaking** | `rate(banditdb_interactions_evicted_total[5m]) > 0` | Silent model degradation: predictions are being discarded before their rewards arrive, so the model stops learning from them. Nothing else surfaces this. |
| **Prediction logging degraded** | `rate(banditdb_wal_dropped_total[5m]) > 0` | The WAL writer is behind. Requests still succeed, so latency and error-rate dashboards look fine while log records are lost. |
| **Cache near capacity** | `banditdb_interactions_pending > 0.9 * max` | Evictions are about to start. Either reward lag has grown or the cap is too low. |
| **WAL queue saturating** | `banditdb_wal_channel_available < 1000` | Precursor to dropped predictions and rejected rewards. |
| **Entropy collapse** | `/health` reports `degraded` | One arm is taking all traffic without a convergence signal. Check `/campaign/:id/diagnostics` — `converged: true` means it is fine. |
| **Reward latency** | p99 of `banditdb_http_request_duration_seconds{endpoint="reward"}` | Rewards block on fsync. A rising p99 usually means disk latency, not application load. |

Two things deliberately have **no** alert:

- **fsync interval tuning.** Measured to be nearly irrelevant (see PRODUCTION_STAGE1 §6); the idle-sync path dominates.
- **Checkpoint frequency.** It affects WAL size and replay time, not durability. Acknowledged writes are already on disk.

---

## Operational tasks

```bash
# Backup, restore, and — the part that matters — verify
./scripts/backup_restore.sh drill /data          # backup then prove it restores

# Durability regression check (used in CI)
./scripts/crash_injection.sh 25 --strict

# Re-measure published limits after any write-path change
python3 benchmark/scale/limits.py
```

### Sizing

Measured on a 12-core host over loopback — treat as a ceiling, not a cloud figure.
Both paths peak at **concurrency 32**: ~10,000 predict/s (p99 4.6 ms) and
~4,400 reward/s (p99 8.0 ms). Throughput degrades past concurrency 64, so size the
client pool rather than assuming more is better. Full tables in PRODUCTION_STAGE1 §6.

### Reward latency is intentional

`POST /reward` does not return until the record is fsynced, so a 200 response means
it survives power loss. That costs about **3.4 ms at concurrency 1**. Group commit
amortises the fsync across concurrent callers, so throughput still reaches ~4,400/s
— but a strictly serial client pays the full latency on every call. Batch or
parallelise reward submission if throughput matters.
