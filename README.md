# NVDA Market Intelligence — roll 21I-0683

A self-operating ML service that, for each instructor replay event, fetches the visible NVDA daily bars, validates
them, checks for drift, estimates `P(next close > current close)`, submits exactly one decision with a persisted
receipt, and retrains, gates and promotes a new model automatically when drift is detected.

Research signal only. It does not give investment advice, trade, or guarantee returns.

## Evaluate it

| | |
|---|---|
| Live service | **https://nvda-21i-0683.onrender.com** (Render, always on) : console at `/` (paste API URL, token, session ID → it starts listening); `/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/lifecycle`, `/metrics` |
| Other way in | `.env` with `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID`, then `docker compose up -d` (or the same keys as Render env vars) |
| Image | `ghcr.io/0mer16/nvda-21i-0683` (tags `latest`, `1.0.N`, commit SHA), built and pushed by GitHub Actions after tests pass |
| Data versions | DVC `data-v1` (through 2017-08-31) and `data-v2` (full), Git tags of the same names, in-repo remote `dvc-storage/`; `evidence/data_snapshots.jsonl` |
| Model lineage | MLflow runs per data version, gate metrics, promotions: `evidence/mlflow/`; serving model: `evidence/model_manifest.json` |
| Drift → retrain → gate → promote, unattended | `evidence/rehearsal/` (drift detected on 8 of 13 checks → retrain → QUALITY_CHECK pass → `nvda-v2` promoted); recheck with `python scripts/verify_evidence.py evidence/rehearsal` |
| Deployed-stack rehearsal | `evidence/compose-rehearsal/` (includes one honest deadline miss and its fix, DECISIONS §8) |
| Alerts → Slack | `evidence/slack/`: a real `NvdaServiceDown` firing + resolved delivered via Alertmanager |
| Decisions, plan, prompts | `DECISIONS.md`, `PLAN.md` (with evolution log), `prompts.jsonl`, `submission.json` |

## Quick start

```bash
cp .env.example .env            # set ROLL_NO; keep DATA_MODE=offline for development; add SLACK_BOT_TOKEN (+SLACK_CHANNEL) or SLACK_WEBHOOK_URL
dvc pull data/nvda.csv.dvc      # or: make data   (in-repo DVC remote, no credentials)
docker compose up --build -d    # app :8000, MLflow :5050, Prometheus :9090, Alertmanager :9093, Grafana :3000
curl localhost:8000/ready
```

On first start the app trains the initial model from `DATASET_PATH`, logs the run to MLflow, gates it and promotes
it. Restarts reuse the promoted model from the `evidence` named volume.

**Replay (instructor session):** set `DATA_MODE=replay`, `MARKET_API_URL`, `MARKET_API_TOKEN`, `SESSION_ID` in
`.env`, then run the same `docker compose up --build -d`. The listener starts automatically; nothing else is needed.
Replay mode refuses to start the agent if credentials are missing (`/health` shows the config error).

**Local rehearsal against the student mock:** set `DATA_MODE=replay`, `MARKET_API_URL=http://mock-market:9000`,
`MARKET_API_TOKEN=mock-token`, `SESSION_ID=mock-01`, then `docker compose --profile mock up --build -d`. The mock
replays 20 synthetic sessions after the development data with a malformed latest bar (event 3), a bad older row (5),
a duplicate (6), and volume plus volatility shifts from event 8. This exercises abstention, drift, retraining and
the gate end to end.

| Command | Purpose |
|---|---|
| `make test` (`docker compose exec app python -m pytest -q`) | Full test suite inside the deployment |
| `make train` (`docker compose exec app python -m nvda.cli train`) | Train on currently visible data → gate → promote or reject |
| `python scripts/verify_evidence.py <dir>` | Recompute data/model hashes, check contract, idempotence, promotions and per-event drift checks from archived evidence |
| `make export` | Copy runtime evidence from the volume to `evidence/runtime/` |
| `docker compose down` | Stop; named volumes (evidence, MLflow, Prometheus, Grafana) are kept |

## Architecture

```
instructor API (HTTPS, bearer) <--poll/submit--  app container
                                                  ├─ agent thread: session poll → FETCH → VALIDATE → DRIFT_CHECK
                                                  │                → PREDICT/ABSTAIN → SUBMIT (SQLite idempotency)
                                                  ├─ trainer thread: drift-triggered retrain → gate → atomic promote
                                                  ├─ evidence thread: outbox → POST /v1/agent-events
                                                  └─ FastAPI :8000  /health /ready /prediction/latest /metrics /agent/status
                       MLflow (runs, artifacts) <─┘        │
Prometheus (scrape, rules) → Alertmanager → Slack          └─ Grafana dashboard "NVDA Market Intelligence — Operations"
```

| Path | Content |
|---|---|
| `src/nvda/policy.py` | Frozen drift, gate and retraining criteria |
| `src/nvda/data.py` | Validation, canonical hash, valid-bar store, CSV loader |
| `src/nvda/features.py`, `model.py` | Causal features, model recipe, walk-forward evaluation |
| `src/nvda/drift.py` | Input and performance drift |
| `src/nvda/lifecycle.py`, `registry.py` | Train, gate, promote/reject, MLflow lineage, serving pointer, fallback |
| `src/nvda/agent.py`, `market.py` | Listener, decision policy, submission and evidence delivery |
| `src/nvda/api.py`, `metrics.py` | REST API and Prometheus metrics |
| `src/nvda/mock_market.py` | Student-built mock of the instructor contract (development only) |

**Runtime evidence** (named volume `evidence`, mounted at `/evidence`): `predictions.jsonl`, `agent_events.jsonl`,
`agent_receipts.jsonl`, `decisions.jsonl`, `snapshots/<session>/<event>.json` (raw received data),
`models/<version>/{model.joblib,meta.json}`, `models/current.json`, `models/promotions.jsonl`,
`model_manifest.json`, `state/agent.db`.

**`/agent/status` states:** `STARTING`, `BOOTSTRAPPING`, `OFFLINE_IDLE`, `LISTENING`, `WAITING`, `PROCESSING`,
`SUBMITTED`, `AWAITING_NEXT_EVENT`, `CLOSED`, `FINISHING`, `FINISHED`, `BACKOFF`, `CONFIG_ERROR`,
`SUBMIT_FAILED`, `BOOTSTRAP_ERROR`. `last_action` is the last agent action enum value written.


### Hosted deployment (Render, always on)

`render.yaml` is a Render Blueprint: Dashboard → New → Blueprint → this repo → Apply. It builds the same Dockerfile
(the DVC data-v2 CSV is baked in and md5-checked), runs one always-on instance with a persistent disk at `/evidence`,
health-checks `/health`, and leaves the replay credentials as secrets to fill in, or to paste in the console at `/`.
Only the app runs there; Prometheus, Grafana, Alertmanager→Slack and MLflow are the Compose stack.

### Public URL (evaluator access)

The stack runs on the student's machine; to give the evaluator a live URL without an account or port forwarding:

```
docker compose --profile public up -d tunnel
docker compose logs tunnel | grep -o "https://[a-z0-9-]*\.trycloudflare\.com"
```

That URL serves the console (`/`) and the API (`/health`, `/ready`, `/prediction/latest`, `/agent/status`, `/metrics`).
It changes if the tunnel restarts. `docker compose stop tunnel` takes it offline.

## Model and evaluation (summary — see DECISIONS.md)

L2 logistic regression (C=0.01) on 11 scale-free causal features, blended 50/50 with the 60-label causal base rate
and clipped to [0.05, 0.95]; a base-rate fallback artifact is always available. Walk-forward (758 out-of-sample days):
Brier 0.2483 vs baseline 0.2507, accuracy 0.545, calibration gap 0.011. Each training run reports Brier, log loss,
accuracy, balanced accuracy and calibration on a chronological holdout, all compared against the baseline.

## Monitoring

Required metrics: `nvda_predictions_total{status}`, `nvda_data_validation_failures_total`, `nvda_drift_detected`,
`nvda_model_retrains_total{outcome}`, `nvda_prediction_latency_seconds`, `nvda_submission_failures_total`.
Additional metrics cover data-quality issues by reason, drift statistics against their thresholds, rolling
Brier vs the baseline, evidence delivery, deadline margin, session phase, serving-model info and readiness.

Alerts in `monitoring/prometheus/alert_rules.yml` cover data quality, drift, submission failures, rejected
candidates, service down and not-ready; they route to Slack via Alertmanager (bot token → `chat.postMessage`, or an incoming webhook;
delivery evidence in `evidence/slack/`).

## Limitations

- Next-day direction is close to a coin flip, with about 1% Brier skill in historical tests.
- Drift thresholds were calibrated on 2013–2018 NVDA data.
- Abstentions happen only for invalid or insufficient data.
- Single instance with SQLite state.
- The mock server is a best-effort reading of the published contract, not the instructor server.
