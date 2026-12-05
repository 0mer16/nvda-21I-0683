# DECISIONS — alternatives, risks, debugging, policy rationale

All numeric criteria referenced here are frozen in `src/nvda/policy.py`. Runtime settings cannot change them.

## 1. Data

**Source handling.** The supplied `all_stocks_5yr.csv` is a 505-ticker dump with a 7th `Name` column, not the
6-column NVDA file the spec describes. `scripts/extract_nvda.py` filters `Name == NVDA`, drops the column, validates,
and writes `data/nvda.csv` (1,259 rows, 2013-02-08 → 2018-02-07, zero invalid rows). The loader accepts either
format, so the instructor can mount either file.

**Versioning.** DVC with an in-repo remote (`dvc-storage/`, ~100 KB) so `dvc pull` works for anyone with read access
and no cloud credentials. v1 = through 2017-08-31 (tag `data-v1`), v2 = full history (tag `data-v2`). Hashes are in
`evidence/data_snapshots.jsonl`. Alternative (Google Drive remote) rejected: OAuth would block graders and CI.

**Validation rules** (`data.validate_bar/validate_snapshot`): required fields present and non-null; prices finite
and > 0; volume finite, integral, ≥ 0 (0 allowed by contract); low ≤ min(open, close); high ≥ max(open, close);
high ≥ low; ISO date that parses; date ≤ as_of. Identical duplicate rows collapse; conflicting duplicates invalidate
that date. Out-of-order snapshots are flagged and sorted. Gaps > 5 calendar days between valid sessions are
flagged as possible missing sessions (warning only — the historical maximum is 4).
Deliberately *not* invalid: large moves. NVDA had a real +29.8% day (2016-11-11) and 17% overnight gaps.

**Malformed / repaired rows.** A `BarStore` keeps the last *valid* observation per date. A valid row in a newer
snapshot overwrites (snapshot is authoritative, including repairs); an invalid row never overwrites and is never
imputed. Raw snapshots are archived unchanged per event (`snapshots/<session>/<event>.json`), so the original
malformed version is preserved after a repair.

**When to abstain.** Only if the `as_of` bar is missing/invalid (`INVALID_DATA`) or fewer than 61 valid bars exist
(`INSUFFICIENT_DATA`). An invalid *older* row is excluded and we still predict. Rationale: the scoring gives
Brier = 1 to an abstention on a clean event, while invalid-data events are excluded from skill scoring. Never
abstain for uncertainty or drift.

## 2. Model

Evidence from walk-forward on the development data (738–758 out-of-sample days, refit every 20):

| Model | Brier | vs baseline |
|---|---|---|
| Instructor baseline (60-label UP rate) | 0.2507 | — |
| Expanding UP rate | 0.2476 | better |
| **L2 logit C=0.01 + 50% base-rate shrink (chosen)** | **0.2483** | +1.0% skill |
| L2 logit C=1 | 0.2531 | worse |
| Gradient boosting (depth 3) | 0.2569 | worse |

Daily direction is close to unpredictable (lag-1 autocorrelation −0.04). Flexible models over-fit noise and lose to
the baseline. Choice: strongly regularised logistic regression on 11 scale-free features (log returns lag 0–4,
10/20-day volatility, 20-day momentum, high/low range, close/open, volume z-score), blended 50/50 with the causal
60-label base rate and clipped to [0.05, 0.95]. Scale-free features matter because price rose 18× and volatility
doubled in five years, and the replay's adjustment basis is unknown. Fit on the most recent 1,000 labelled rows.

**Number of models: 2.** The primary model plus a base-rate fallback artifact (`nvda-baserate-v1`, hashed and
versioned). The fallback serves whenever the primary is missing, fails its hash check or produces a non-finite
probability, so `MODEL_UNAVAILABLE` should never be needed.

**Leakage controls** (tested in `tests/test_leakage.py`): features use only rows ≤ t; the label of row t needs close
t+1; the base rate at t uses labels t−60..t−1 (all observable at t's close); `trained_through` is the date of the
last close used by any label and never exceeds `as_of`; walk-forward refits only on rows < t.

## 3. Drift (bias = systematic data change or systematic error on matured outcomes)

Input drift compares the latest visible window against the serving model's reference (250 returns ending at its
training cutoff). Thresholds were calibrated on 2014–2018 with the reference ending 20 bars before the test window:

| Statistic | Window | Threshold | Historical behaviour |
|---|---|---|---|
| KS two-sample on log returns | 20 | ≥ 0.45 | max 0.41, never fired |
| Volatility ratio (std recent / ref) | 20 | ≥ 2.5 or ≤ 0.35 | 99th pct 2.86; fires 2.4% (real shocks) |
| Log-volume mean shift (ref std units) | 20 | ≥ 2.5 | max 2.24, never fired |
| Return-mean shift (z) | 20 | ≥ 4.0 | max 3.37, never fired |
| Fast volatility ratio | 5 | ≥ 3.0 | with fast volume: 1.1% of days |
| Fast log-volume shift | 5 | ≥ 3.0 | 99.5th pct 3.05 |

The fast 5-bar detectors exist because the replay may be short. A 3× volatility shift needs about 14 events to
cross the 20-bar threshold, but only about 5 for the fast detector.

Performance drift: rolling Brier of our matured predictions vs the baseline over the same events (window 20,
min 10 matured). Detected if model − baseline > 0.05. Labels mature only when both the as_of and target bars are
valid in the store.

Malformed data is a data-quality issue, not drift. Drift is computed only from valid rows; an invalid `as_of` bar
skips the input-drift test for that event.

**Actionable alert** = drift detected AND (previous event was not drifting OR ≥ 10 events since the last retrain
request). Without the cooldown a persistent regime would retrain on every event.

## 4. Retraining, gate, promotion, fallback

- Every actionable alert triggers retraining in a single background worker. Polling and prediction are never
  blocked; the next event picks up the new pointer.
- **Blocked** if fewer than 300 valid labelled rows, or if the triggering snapshot has more than 10% invalid rows.
  The trigger is stored as `retrain_pending` and retried automatically on later events.
- **Gate** (candidate fitted without the last 60 labelled rows, evaluated on them):
  1. probabilities finite and in [0, 1];
  2. candidate Brier ≤ baseline Brier + 0.005;
  3. |mean p − observed UP rate| ≤ 0.10 (calibration);
  4. candidate Brier ≤ incumbent Brier + 0.005 on holdout rows the incumbent never trained on (when ≥ 20 such
     rows exist; otherwise the incumbent has seen the holdout, so the comparison would be biased and is not used).
- **Pass** → refit on all safe data, sanity-check the last prediction, write an immutable artifact, then swap
  `models/current.json` atomically. Old and new version and hash are recorded in `promotions.jsonl`, MLflow
  (tags `decision=promoted`, `serving=true`) and a PROMOTE event, including the serving version read back after
  the swap.
- **Fail** → artifact archived, MLflow run tagged `decision=rejected`, REJECT event; the incumbent keeps serving.
- Tests demonstrate both promotion and rejection (a constant 95% candidate fails calibration and Brier), a blocked
  retrain, and fallback after a corrupted artifact.

## 5. Agent and reliability

- Rule-based policy (no LLM): poll session → per phase choose tools. OPEN on a new event: FETCH → identity check
  (session/event/as_of must match, else discard and re-poll) → VALIDATE → DRIFT_CHECK → optional RETRAIN → PREDICT
  or ABSTAIN → SUBMIT.
- **Idempotency:** the exact envelope is written to SQLite (`predictions` keyed by session and event) *before*
  POST. A restart resends the stored payload byte-for-byte; an accepted event is never decided again; a repeated
  poll is not a new event.
- **Retry policy:** 429/503/network errors retry with backoff, honouring Retry-After, until 0.5 s before the
  deadline. 401/403/422/409 are logged and not retried blindly. In CLOSED, one identical retry can recover a
  receipt for an unconfirmed submission.
- **Evidence:** every action goes to `agent_events.jsonl`; in replay mode all but FETCH are queued in a SQLite
  outbox with stable `evidence_id`s and delivered by a separate thread until `evidence_deadline_utc`, so predictions
  are never delayed. Receipts go to `agent_receipts.jsonl`. Details are sanitised (no NaN) and capped under 64 KiB.
- **Offline mode** trains/loads the model and serves the API; it never constructs a market client.
- **Session ID:** if the server's `session_id` differs from `SESSION_ID`, it is logged as an ERROR and the
  server's (authoritative) value is used, so a configuration typo does not cost every event.

## 6. Infrastructure

- Single app container: FastAPI, with the agent loop, trainer and evidence sender as threads. Fewer moving parts
  than a separate worker plus queue, and the API stays responsive.
- MLflow server (SQLite + served artifacts) as a separate service. MLflow outages are logged and never block
  training or serving; the serving pointer (`current.json`) is the source of truth.
- Alertmanager does not expand env vars in its config, so the Slack webhook is written to `/tmp/slack_url` at
  container start and referenced with `api_url_file`. It is never in Git or a mounted file.
- CI uses `GITHUB_TOKEN` for GHCR (no stored registry secrets) and smoke-tests the built image before pushing.

## 7. Risks and limitations

- Predictive edge is small (≈1% Brier skill historically) and may vanish in replay. There is no guarantee of
  returns; this is a research signal, not advice.
- Drift thresholds were calibrated on 2013–2018 NVDA; a very different regime may raise more alerts (bounded by
  the cooldown).
- The calendar-gap check cannot distinguish long exchange closures from missing data (it is a warning only).
- Single replica; SQLite state on a named volume (adequate for one service instance).

## 8. Debugging log

- Walk-forward first refit with `upto=t-1`, which dropped an observable label. Fixed to `upto=t`; a leakage test
  pins the rule.
- `process_event` called before any session poll had `session_id=None`, so the SQLite primary-key lookup returned
  nothing. It now adopts the session id from the event.
- Flaky-network test initially failed because the mock's injected 503s also hit `/v1/session`. The agent behaved
  correctly (backoff); the test now polls until the decision is made.
- The registry cached a verified model in memory, so on-disk corruption did not trigger fallback until restart.
  Kept as intended behaviour; the test simulates a fresh process.
- winget could not download Docker Desktop on the lab network (0-byte download), so it was installed manually.
- MLflow's fluent and client `end_run`/`set_terminated` print an emoji; on a Windows cp1252 console this raised
  `UnicodeEncodeError` inside our logging, and the error handler crashed on the same character. Training and
  promotion were unaffected (the MLflow failure is isolated by design), but run ids were lost and three runs were
  left RUNNING. Fixes: explicit `MlflowClient` calls that keep the run id, stdout/stderr reconfigured with
  `errors="backslashreplace"` at package import, and the three aborted runs closed as FAILED with a reason tag.
  Linux containers use UTF-8 and were not affected; this was found while recording the lineage runs on the host.
- Host port 5000 refused binding (WinError 10013) on the lab laptop, so MLflow is published on host port 5050.
- Compose rehearsal (14 events, 10 s windows): evt-0002 took 10.2 s and was submitted 0.3 s after the deadline
  (409, correctly not retried); the other 13 took 0.4–2 s. It coincided with Grafana/MLflow first-start
  migrations (disk contention) and the evidence thread's first backlog flush, with one fsync per SQLite commit.
  Fixes: evidence uploads pause while an event is being decided (checked per item), and SQLite uses WAL +
  `synchronous=NORMAL` (still durable across process crashes). The live event window defaults to 90 s.
