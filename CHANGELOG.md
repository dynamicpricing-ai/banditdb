# Changelog

## v2.5.0 — Decision model in Parquet footers

**Parquet shards name the decision model behind their features.** When a
campaign's `metadata` has a `decision_model` (for example
`{"provider": "typesafe", "name": "jev", "version": "claims-v3", ...}`), each
export shard for that campaign carries it as JSON in the Parquet footer under
`banditdb.decision_model`. A shard read on its own can then be traced to the
model version that produced its context. Read it with
`pyarrow.parquet.read_metadata(path).metadata[b"banditdb.decision_model"]`.
Campaigns without `decision_model` write no key. Columns and rows are unchanged.

The value is the campaign's metadata when the shard is written. If a campaign id
is deleted and recreated within one WAL segment, older rows in that shard get
the new campaign's model.

## v2.4.1 — Metrics-only key

**`BANDITDB_METRICS_KEY`** opens the operator view of `/metrics` and no other
route. Dashboards and scrapers no longer need a no-tenant API key, which also
reads every tenant's campaigns. Values under 32 characters are ignored.
`deploy/set-metrics-key.sh` generates one on the VM without printing it.

## v2.4.0 — Decision provenance in exports

**Every exported decision carries its provenance.** Parquet shards gain:

| Column | Content |
|---|---|
| `reward_status` | `rewarded`, `expired` or `evicted` |
| `arm_propensities` | every candidate arm's probability under the logging policy, as JSON with sorted keys |
| `input_uri`, `input_sha256`, `input_media_type` | the decision's `input_ref` |
| `cost__<resource>`, `lambda__<resource>`, `remaining__<resource>` | per pacing resource: cost charged for the chosen arm, the shadow price the scoring used, and the budget left before the decision |

Columns are added before the `feature_*` columns; readers that select by name
are unaffected. The budget state is captured as the decision is scored, so
`lambda__` is the price that shaped it; `remaining__` is approximate when
predictions run concurrently. Provenance travels with a reward that carries its
prediction, so late rewards keep it.

**Unrewarded decisions (opt-in).** With `BANDITDB_EXPORT_UNREWARDED=1`, a
prediction that leaves the pending cache without a reward is written to the WAL
as a `PredictionExpired` record and exported at the next checkpoint with `reward`
and `rewarded_at` null. Off by default: those rows change the result for anyone
averaging `reward` over the export. A binary from before this release skips the
new record on replay.

The Parquet export moved from `src/engine.rs` to `src/export.rs`; its public
functions are still reachable as `banditdb::engine::*`.

## v2.3.3 — Corner-case hardening

- **Decay is now D-LinUCB forgetting** (`A' = γA + (1−γ)I`, `b' = γb`). Each
  direction widens toward the cold prior and stops there. Previously `A⁻¹` was
  scaled by `1/γ` without limit, so an arm receiving no rewards passed the prior
  after one checkpoint and overflowed to infinity after enough of them. θ now
  shrinks slightly toward zero as data is forgotten instead of staying fixed.
  `decay_half_life_hours` is unchanged. Cost is O(d³) per arm per checkpoint.
- A checkpoint that fails after applying decay no longer re-applies the same
  interval on retry.
- `alpha` must be in `[0, 1e6]` at campaign creation. Larger values made scores
  infinite and propensities NaN.
- Checkpoints refuse to write NaN or infinity (which serialise as `null` and
  cannot be read back); the error names the campaign and arm, and the previous
  checkpoint and WAL are left intact. Rank-one updates that would produce a
  non-finite arm are skipped.
- Parquet export writes one shard per context length, so a campaign id recreated
  with a different `feature_dim` no longer panics the export. An export failure
  no longer fails the checkpoint.
- WAL replay no longer stops at a line that is not valid UTF-8; the damaged line
  is skipped like any other unparseable record. A WAL ending in a partial record
  is repaired at startup before new records are appended: JSON gets its missing
  newline, a binary WAL is cut back to its last complete frame (removed bytes are
  kept in `<wal>.damaged-tail`).
- Parquet export includes rewards that arrive after the checkpoint that rotated
  their prediction out of the WAL. Such rewards now carry the prediction in their
  WAL record, so they are larger than before.
- Archived campaigns are frozen for rewards too: `POST /reward` and
  `/campaign/:id/interact` return 404 while the campaign is archived. The pending
  interaction is kept and can be rewarded after a restore.
- Progressive campaigns with a `neural_thompson_sampling` challenger now size the
  challenger's arms for the embedding space. They were sized for the raw context,
  so challenger predictions, retrains and checkpoints panicked. Existing campaigns
  return an error on challenger draws until their next retrain rebuilds the arms.
- Progressive rejects a neural `base` and nested Progressive at creation.
- The neural replay buffer is written with each checkpoint
  (`neural/<campaign>.buffer.<generation>`) and restored at startup. Arms are
  rebuilt from this buffer at every retrain, so an empty buffer after a restart
  made the first retrain discard what they had learned. The regularisation
  anchor W₀ is saved beside the weights (`<campaign>.safetensors.w0`) instead of
  being re-randomised on restart.
- Retrains no longer add the whole replay buffer to each arm's `reward_count`
  and `total_reward` again. Counts already inflated by earlier versions stay as
  they are. Predictions and rewards that arrive while arms are being rebuilt
  are no longer dropped from the counters.
- Training no longer holds the neural lock or the campaign map: rewards and
  diagnostics for a campaign are not blocked while its network trains, and a
  campaign create or delete no longer stalls every request behind a retrain.
  Re-accumulation embeds the buffer in batches instead of one entry at a time.
- Creating a Progressive campaign without a neural challenger logs a warning:
  its tournament always ties (both sides learn identical models), so traffic
  stays at 90/10. Documented in the README and the OpenAPI spec.
- Thompson Sampling propensities are estimated from 1,024 independent posterior
  draws per prediction (`BANDITDB_TS_PROPENSITY_SAMPLES`), up from an adaptive
  8–64 that counted the decision itself as a draw. The old estimate reported
  arms with a few percent probability as 0 and inflated the propensity of rarely
  chosen arms. Each draw is now one scalar normal per arm instead of a
  d-dimensional sample, so the larger count costs no more than before and less
  from d≈64 up; the per-arm Cholesky factor and its O(d³) recompute after every
  reward are gone, and the memory estimate for Thompson campaigns halves.
- The WAL size trigger is on by default: a checkpoint is taken when the WAL
  exceeds 128 MB (`BANDITDB_MAX_WAL_SIZE_MB`, `0` disables). With neither
  trigger set the WAL previously grew without bound.
- Recovery, the Parquet export and WAL rotation stream the WAL instead of
  loading it into memory.
- Checkpoint serialisation and its fsyncs run on a blocking thread instead of an
  async worker, and the checkpoint is serialised once instead of twice.

## v2.3.2 — Decision input references

**`input_ref` on every decision.** `/predict`, `/batch_predict` and
`/campaign/:id/interact` accept an optional
`{"uri", "sha256"?, "media_type"?}`: a pointer to the document, record or
manifest the decision was made from. It is written to the WAL with the
prediction, survives restarts and checkpoints while the reward is pending, and
travels with the reward when the prediction's own WAL record was dropped under
load. BanditDB stores the pointer only, never the content.

URIs with credentials (`user:password@host`) or credential query parameters
(`X-Amz-Signature`, `sig`, `token`, `access_token`, `api_key`, …) are refused with
a 400 before anything is scored or logged, since the WAL cannot be purged. `uri`
is capped at 512 bytes and counts toward `BANDITDB_MAX_PENDING_BYTES`. A bad
`input_ref` in `/batch_predict` fails only its own item.

Older WALs and checkpoints replay unchanged. Parquet export columns for
`input_ref` follow in a later release.

- Documented the campaign `metadata` keys the SDKs and tools read: `features`,
  `context`, and `decision_model` (`provider`, `name`, `version`, `questions`) for
  campaigns whose context comes from a decision model. No server change.

## v2.3.1 — Per-tenant Parquet exports

**Tenant shards get a directory per tenant.** A tenant campaign's shards are now
written to `exports/{tenant}/{campaign}_{micros}.parquet`. Before, the writer kept
only the last path component of the namespaced id, so in tenant mode:

- every tenant's shards landed flat in `exports/` as `{campaign}_{micros}.parquet`,
  and two tenants' same-named campaigns could not be told apart;
- retention never matched them, so tenant shards were **never pruned** and
  `exports/` grew until the volume filled;
- `GET /export` with a tenant key listed nothing.

Retention also matched by prefix, so pruning `checkout` deleted `checkout_v2`'s
shards too; it now matches the campaign exactly. Campaigns without a tenant keep
the flat layout, unchanged.

Upgrading: shards already written flat by tenant campaigns are left in place and
no longer pruned or listed to tenants; they cannot be attributed to a tenant.
On a tenant-mode instance, every top-level `exports/*.parquet` is such a shard
and can be deleted once nothing reads it.

## v2.3.0 — Budget constraints (Lagrangian pacing)

**Capacity-constrained campaigns.** `POST /campaign` accepts a `pacing` block:
one or more resources, each with a `budget`, a `horizon` (in decisions) and
per-arm `arm_costs`. Scoring subtracts a learned shadow price per unit of cost,
and an arm whose cost exceeds the remaining budget is masked. Prices adapt by
projected gradient descent toward the target spend rate. Arms added later accept
`costs`. `GET /campaign/:id/pacing` reports budget, consumption and prices;
`banditdb_pacing_*` metrics are tenant-scoped. Theory in
`docs/lagrangian_pacing_mathematics.md`.

Behaviours worth knowing:

- Budget is spent at **predict**, not reward. A recommendation never acted on
  still consumes budget.
- Budget never resets. Once spent, costly arms stay masked until the campaign is
  recreated. Pacing config is immutable after creation.
- `arm_costs` keys are not checked against the campaign's arms; a misspelt arm
  name leaves the real arm at cost 0.
- A pacing predict writes one extra WAL record and returns 503 when the WAL cannot
  take it; non-pacing campaigns are unaffected.
- **Downgrading to 2.2.x silently drops pacing**: older binaries ignore the
  `pacing` field and skip `PacingConsumed` records, so constrained campaigns
  become unconstrained without error.

**Memory limits**

- `BANDITDB_MAX_TOTAL_CAMPAIGN_BYTES` bounds the estimated memory of all campaigns
  together (default: half the memory available to the process; `0` disables).
  Recovery never refuses; an instance over the ceiling admits nothing new.
- `BANDITDB_MAX_PENDING_BYTES` (default 512 MiB) bounds the pending-interaction
  cache by bytes, which binds first for wide contexts.
- New gauges: `banditdb_interactions_pending_bytes`,
  `banditdb_campaign_bytes_reserved`, `banditdb_campaign_bytes_limit`.

**Access**

- `POST /checkpoint` now requires an operator key; tenant keys get 403.

## v2.2.1 — Durability and isolation fixes

Fixes from a durability and multi-tenant audit. No API changes; data written by
2.2.0 and earlier recovers as before. Downgrading to 2.2.0 or 2.1.0 still works,
but loses the lossless `checkpoint.prev` fallback described below.

**Acknowledged writes that could be lost or applied twice**

- A checkpoint taken under traffic could apply some rewards twice after the next
  restart: the WAL offset and the memory snapshot were taken at different times.
  They are now taken together.
- Two overlapping checkpoints (manual endpoint, automatic task, shutdown) could
  discard acknowledged rewards. Checkpoints now run one at a time.
- A reward whose prediction record had been dropped under WAL backlog was
  acknowledged but lost on restart. The reward record now carries the prediction.
- A WAL write that failed after its retries could still be acknowledged, and each
  retry left a torn or duplicated record behind. Failed writes are now refused and
  truncated away.
- Changing `BANDITDB_WAL_FORMAT` on an existing data directory silently lost every
  later record. The WAL keeps its format until the next checkpoint converts it.
- Falling back to `checkpoint.prev` lost every event between the two checkpoints.
  Rotation now keeps that WAL segment as `wal_segment.N`, and the rotated WAL starts
  with a record naming its checkpoint, so recovery rebuilds the full history.
  **Back up `wal_segment.*` alongside `checkpoint.prev`**; `scripts/backup_restore.sh`
  does.

**Requests that could crash or corrupt the engine**

- `interact` accepted a context of the wrong length or an unknown arm. A wrong
  length was logged and then panicked — on every restart after it, too. Both are
  now rejected before anything is logged, and replay skips such records from
  older WALs.

**Tenant isolation and limits**

- `/metrics` listed every tenant's campaigns to any valid key. It is now scoped:
  a tenant key sees its own campaigns, an operator key sees everything, and
  anonymous public metrics carry process health only.
- Adding arms bypassed both the per-tenant memory budget and
  `BANDITDB_MAX_CAMPAIGN_BYTES`. Both are now enforced. **Set
  `BANDITDB_MAX_CAMPAIGN_BYTES` in production** — unlimited lets one request exhaust
  the machine. `deploy/setup-vm.sh` sets 2 GiB.
- Tenant changes were applied in memory before reaching disk, and fsync errors were
  ignored: a failed revocation could take effect and then vanish on restart, and a
  retried tenant removal could report success without persisting.

## v2.2.0 — Campaign memory reporting

- The tenant campaign list reports `bytes_reserved`, what each campaign reserves
  against the tenant's memory budget, so a console can show usage rather than only
  the ceiling.

## v2.1.0 — Runtime tenant provisioning

Keys were read from `BANDITDB_API_KEYS` once at startup, so adding a tenant meant
editing configuration and restarting. A hosted control plane cannot work that way.

- **`PUT /admin/tenants/:id`** creates or updates a tenant: key digests, quotas and
  status. Idempotent, so a control plane can retry until it succeeds.
  **`DELETE`** revokes a tenant's keys and deliberately leaves its campaign data
  intact. **`GET`** returns keys, quotas and per-key last-used times.
- **`GET /admin/tenants/:id/campaigns`**, plus `/report` and `/diagnostics` per
  campaign, let a console render dashboards without holding a usable tenant key.
- **`GET /limits`** reports a caller's quotas and current usage.
- Keys are stored as **SHA-256 digests**, never in the clear. A digest lookup is
  also O(1), replacing a constant-time scan over every configured key that cost
  more than scoring once a few hundred tenants existed.

Provisioning routes carry their own credential, **`BANDITDB_PROVISION_KEY`**, and
sit outside the API-key auth layer: no tenant key at any role can reach them. With
the variable unset the routes return 404.

Two behaviours worth knowing:

- A provisioned tenant is **always namespace-scoped**, regardless of
  `BANDITDB_TENANT_MODE`. Hosted tenants sharing a process without isolation would
  be a cross-tenant leak, and that must not be switchable by an environment variable.
- A tenant whose status is not `active` authenticates and is then refused with a
  message naming suspension, so a lapsed subscription reads as "suspended" rather
  than "bad key".

Three endpoints support a hosted console:

* **`DELETE /admin/tenants/:id/campaigns`** erases a tenant's campaigns. Kept
  separate from revoking credentials, because losing a key must never destroy
  models — erasure has to be asked for by name. This is what makes "delete my
  organization" mean it.
* **`GET /admin/tenants/:id/requests`** returns a bounded ring of that tenant's
  recent requests with status and latency, so a console can answer "what did my
  last few calls do?". In memory and capped at 50 per tenant: a debugging window,
  not an audit trail — `BANDITDB_AUDIT_LOG` remains the durable record.
* **`POST /admin/tenants/:id/campaigns/:campaign/predict`** and
  **`/admin/tenants/:id/reward`** let a console drive a campaign for an
  in-browser playground. Rewards are scoped to the tenant that owns the
  interaction, so the provisioning credential cannot be pointed at another
  tenant's id.

A tenant's footprint is bounded by **bytes**, not campaign count:
`max_campaign_bytes` is now enforced as a cumulative budget across all of a
tenant's campaigns, using the same `campaign_memory_estimate` the instance-wide
ceiling uses. Count alone is a poor proxy — the same number of campaigns can mean
kilobytes or gigabytes — and the budget also gates neural campaigns without a
separate rule, since a 256-dimensional neural campaign reserves ~105 MB for its
replay buffer and simply will not fit a small plan.

The figure is a *reservation*, not a measurement: a replay buffer is counted full
from day one, because admission control reserves the capacity a campaign grows
into rather than sampling what it occupies today.

An engine with `BANDITDB_PROVISION_KEY` set never falls back to open access. The
registry treats "no keys configured at all" as open mode for local development,
and a control-plane-managed engine matches that description between boot and its
first signup — which would have granted admin to anonymous callers during exactly
the window a freshly deployed node is most exposed.

Per-key usage is tracked in memory and written out when the store is persisted for
another reason — best effort by design, since recording it on disk per request
would put a write on the authentication path.

## v2.1.0 — Campaign admission control

Closes the "no cap on campaign count" gap from `docs/ROADMAP.md`.

- **`BANDITDB_MAX_CAMPAIGNS`** (default 10,000) bounds how many campaigns an instance
  will create. Previously unbounded: a retrying client or a test suite pointed at the
  wrong host could create campaigns until the process ran out of memory.
- **`BANDITDB_MAX_CAMPAIGN_BYTES`** (default 0 = unlimited) bounds one campaign's
  estimated steady-state memory. Count is a poor proxy for cost — two arms at d=4 is
  ~300 bytes, six arms over a 256-dimensional neural embedding is ~105 MB, nearly all
  replay buffer. Because arms, dimension and algorithm are fixed at creation, the
  footprint is computed exactly rather than estimated.
- Both return **403** with the limit and the current usage named, via a new
  `EngineError::LimitExceeded`.

Enforced on the create path only. Recovery and WAL replay bypass both checks by
design, so lowering a limit below what an instance already holds cannot make it
unrecoverable. Archived campaigns still count, because their state stays resident.

Defaults are chosen to change no existing behaviour: the size ceiling is off, and
10,000 campaigns is far above any current deployment.

## v2.1.0 — Dynamic arms

Arms are no longer fixed at campaign creation.

- **`POST /campaign/:id/arms`** (admin) adds an arm to a live campaign. Optional
  `warm_start` centres the new arm's ridge prior on the mean θ of the arms that
  already exist — the population, the arms in its `group`, or an explicit list —
  so it starts from a sensible estimate instead of from zero. `strength` is in
  pseudo-observations; at the default 1.0 the arm keeps a cold arm's uncertainty
  and is still explored.
- **`POST /campaign/:id/arms/:arm_id/status`** (admin) pauses, retires, or
  reactivates an arm. Exclusion is soft: matrices are untouched and the arm keeps
  learning from rewards for predictions already in flight. Pausing the last active
  arm is refused.
- **`eligible_arms` / `exclude_arms`** on `/predict` and `/batch_predict` narrow the
  candidate set for one request without changing any state. Filtering happens before
  propensities are computed, so logged propensities still describe the policy that
  ran and off-policy evaluation stays valid.

Behaviour changes worth noting on upgrade:

- `selection_entropy`, `converged`, and `leading_arm` now cover **active arms only**.
  Campaigns with no paused arms are unaffected.
- `/campaign/:id`, `/report`, and `/diagnostics` gained per-arm `status` and `group`;
  `/diagnostics` gained `active_arm_count`.
- Checkpoints written by older versions load unchanged — arms without a stored status
  load as active, which is what they were.
- Neural campaigns: a warm-start prior lives in the current embedding space, so the
  next retrain effectively discards it. Status and group survive retraining.

## v2.0.0 — Production hardening

Closes the durability, isolation, and operational gaps found by three independent
audits. The plan, the reconciliation of those audits, and the measured limits are in
[`docs/PRODUCTION_STAGE1.md`](docs/PRODUCTION_STAGE1.md).

**The headline change: an acknowledged write is now genuinely durable.** Before this
release, `POST /reward` returned 200 as soon as the event was queued in memory — a
crash a millisecond later lost it silently. It now returns only once the record is
fsynced to disk.

---

### Breaking changes

Read this section before upgrading. Several of these fail *silently* — the service
stays up and returns 200s while something you depend on stops working.

#### `/metrics` requires authentication

Previously public. It names campaigns and arms, which in tenant mode exposes your
customer list, so it now needs a reader key.

**A Prometheus scraper will start receiving 401 with no other symptom.** Either give
the scraper a key, or restore the old behaviour:

```bash
BANDITDB_METRICS_PUBLIC=true
```

#### `/health` no longer returns campaign data

The public probe returns `{status, version, features}` only. It sits outside the auth
layer, and the campaign IDs it used to expose carry the tenant prefix — enough for an
anonymous caller to enumerate tenants.

Per-campaign entropy moved to **`GET /health/detail`**, which requires a reader key
and is tenant-scoped. Anything parsing `campaigns` out of `/health` must move.

Kubernetes and load-balancer probes are unaffected.

#### CORS denies all origins by default

Browsers could previously call the API from anywhere, so a key in client-side code
was usable by any site. Set an explicit allow-list:

```bash
BANDITDB_CORS_ORIGINS=https://app.example.com,https://admin.example.com
# or "*" to restore the old behaviour
```

#### Rewards outside `[0, 1]` are rejected

The documented contract was always `[0, 1]`, but the engine accepted anything finite
and quietly corrupted the arm's confidence bounds. Out-of-range values now return
**400**. Callers relying on the old leniency must clamp or rescale.

#### The Rust library write API is async

`reward`, `interact`, `add_campaign`, `delete_campaign`, `archive_campaign`, and
`restore_campaign` return futures — they await the WAL fsync. Add `.await` at every
call site. Sync helpers that call them must become `async fn` too.

HTTP users are unaffected.

#### One process per data directory

`DATA_DIR` is now protected by an exclusive `flock`. A second process refuses to
start rather than interleaving WAL writes and corrupting both copies. If you ran
multiple instances against one volume, that was silently destroying data.

---

### Durability

- **Acknowledged rewards and campaign lifecycle changes are fsynced before the call
  returns.** RPO for acknowledged writes is zero.
- **Predictions are explicitly best-effort.** Under WAL backpressure a prediction
  *log record* is dropped rather than failing the request — watch
  `banditdb_wal_dropped_total`. Model state is never affected.
- **Crash-safe checkpointing.** The checkpoint is fsynced, the directory entry is
  fsynced, and the previous generation is retained as `checkpoint.prev`. A corrupt
  checkpoint falls back to it; if neither is readable the server **refuses to start**
  instead of coming up empty and overwriting the evidence.
- **Fixed: WAL rotation discarded committed data.** Rotation rewrites the WAL to
  begin at the checkpoint boundary, but the recorded offset was the pre-rotation
  absolute position. Recovery seeked to that byte in the *new* file and skipped
  everything before it. Reproduced deterministically: 41 fsynced, acknowledged
  rewards lost across one checkpoint and restart.

### Concurrency

- **Fixed: deadlock between prediction and neural retraining.** `predict` held
  `arms.read()` then wanted the neural mutex; retraining held the mutex then wanted
  `arms.read()`. With a writer queued, `parking_lot`'s task-fair `RwLock` completed a
  three-way cycle and the server stopped serving. Predictions now read an immutable
  weight snapshot and take no neural lock at all.
- Retraining no longer stalls predictions; it works on a private copy and swaps the
  published pointer when finished.
- Neural retraining is decoupled from checkpointing and runs on its own cadence
  (`BANDITDB_RETRAIN_POLL_SECS`).

### Isolation and access control

- Tenant ownership enforced on `/reward` (previously identified its target by
  interaction ID alone, so any tenant could write into another's model) and `/export`
  (which listed every tenant's shards).
- `BANDITDB_REQUIRE_AUTH=true` makes a missing key set fatal at startup instead of
  silently granting admin to every caller. Enabled by default in the Helm chart.

### Resource limits

- Pending-interaction cache is bounded (`BANDITDB_MAX_PENDING_INTERACTIONS`, default
  100,000). It previously had a TTL but no capacity limit — at 1,000 predictions/sec
  that is 86.4M records and an OOM kill.
- Parquet export retention (`BANDITDB_EXPORT_RETAIN_SHARDS`, default 50). `exports/`
  grew unbounded until the volume filled, at which point checkpointing fails.
- Context values are validated for finiteness *and* magnitude
  (`BANDITDB_MAX_CONTEXT_MAGNITUDE`, default 1e6). `1e155` is finite but squares to
  infinity in the rank-one update, and the resulting NaN persisted through the
  checkpoint and survived restart.
- Unmatched predictions travel in the checkpoint instead of being rewritten to the
  WAL on every checkpoint.

### Operations

- New: [`docs/OPERATIONS.md`](docs/OPERATIONS.md) — every environment variable, every
  metric, and the alerts worth wiring up.
- New metrics: `banditdb_wal_dropped_total`, `banditdb_wal_fsync_total`,
  `banditdb_interactions_pending`, `banditdb_interactions_evicted_total`.
- New: `scripts/backup_restore.sh` with a `drill` mode that restores into a throwaway
  directory and boots it — a backup nobody has restored is a hypothesis.
- New: `scripts/crash_injection.sh`, SIGKILL at randomised points during
  checkpointing. Runs in CI.
- `cargo-deny` in CI. Two advisories fixed by upgrade (crossbeam-epoch, rand); one
  documented with reachability analysis (fast-float via polars, write-only path).
- `entrypoint.sh` no longer fails under Kubernetes: it dropped privileges
  unconditionally, which conflicted with the chart's own `runAsNonRoot`.

### Performance

Measured on a 12-core host over loopback. Both paths peak at concurrency 32.

| Path | Throughput | p99 |
|---|---|---|
| `/predict` | ~10,000/s | 4.6 ms |
| `/reward` | ~4,400/s | 8.0 ms |

Recovery replays 100,000 events (38 MB WAL) in **0.6 s**, so restart time is
dominated by scheduling rather than by BanditDB.

**Reward latency rose from ~0.3 ms to ~3.4 ms at concurrency 1** — that is the cost
of waiting for the fsync. Group commit amortises it across concurrent callers, so
parallel submission still reaches ~4,400/s while a strictly serial client pays the
full latency on every call. Batch or parallelise reward submission if throughput
matters.

### Toolchain

Requires **Rust 1.97+** to build from source. `ethnum` 1.5.2 (reached via polars)
fails to compile on recent rustc — `mem::transmute(())` into an 8-bit
`TryFromIntError`, which newer transmute size checking rejects. Pinned to 1.5.3,
which fixes it. Pre-built binaries and the Docker image are unaffected.

### Known gaps

Documented rather than hidden — see `docs/ROADMAP.md`:

- No cap on campaign count; Stage 1 assumes trusted admin credentials.
- Progressive promotion/rollback is not covered by a gating test (candle cannot seed
  the CPU RNG, so neural init is nondeterministic).
- Single-writer, single-node. No HA.
- Multi-tenancy is logical isolation, not a hard boundary between mutually hostile
  tenants.

---

## v1.0.4 and earlier

See the git history.
