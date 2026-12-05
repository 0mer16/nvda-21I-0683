# PLAN — NVDA Market Intelligence (roll 21I-0683)

This file is the initial plan (first commit) and its evolution log. Later changes are appended under
"Evolution" with the reason; the original plan text is not rewritten.

## Goal

A self-operating service that, for every instructor OPEN event, fetches the visible NVDA daily bars,
validates them, checks drift, predicts P(next close > current close), submits exactly one decision with
a persisted receipt, and retrains + gates + promotes automatically when drift is detected. Monitored with
Prometheus/Grafana/Alertmanager→Slack. Packaged with Docker Compose, CI on GitHub Actions → GHCR.

## Findings that shape the plan (from profiling the supplied CSV)

- Supplied file is the full S&P-500 5-year dump (505 tickers, 7 columns incl. `Name`). NVDA subset:
  1,259 rows, 2013-02-08 → 2018-02-07, no nulls / duplicates / OHLC violations, integer volume.
- Price rises $12 → $229, daily return volatility 1.3% → 2.9%: features must be scale-free.
- Real extreme moves exist (+29.8% on 2016-11-11): validation rejects structural violations, not big moves.
- UP rate 54%; lag-1 return autocorrelation −0.04. Walk-forward (738 OOS days) Brier:
  baseline(60-label UP rate) 0.2507, expanding UP rate 0.2476, L2-logit C=0.01 0.2490, logit C=1 0.2531,
  gradient boosting 0.2569. → Flexible models lose; use a strongly regularised, base-rate-shrunk model.
- Abstaining on a clean event costs Brier 1.0 → the service must always be able to predict (fallback).

## Decisions (justified in DECISIONS.md)

| Area | Decision |
|---|---|
| Data | Reproducible extraction script (filter `Name==NVDA`, drop column) → `data/nvda.csv`, DVC-tracked; v1 snapshot through 2017-08-31, v2 full; in-repo DVC remote. Loader accepts either file format. |
| Validation | Structural rules (finite, positive prices, OHLC consistency, integer volume ≥ 0, valid unique dates ≤ as_of). Conflicting duplicate date → date invalid. Valid-bar store keeps last valid observation per date; latest snapshot corrections overwrite. |
| Model | L2 logistic regression (strong regularisation) on ~10 scale-free features, blended 50/50 with the 60-label base rate, clipped [0.05, 0.95]. Fallback = base-rate model (always available). |
| Evaluation | Expanding-window walk-forward + final chronological holdout; Brier primary, also log loss, accuracy, balanced accuracy, calibration gap, all vs the causal baseline. |
| Drift | Input: KS on last-20 log returns vs training reference, volatility ratio, log-volume shift. Performance: rolling Brier on matured labels vs baseline (min sample). Thresholds calibrated on history for a low false-alarm rate. |
| Retraining | Edge-triggered (new alert) with cooldown; background worker; blocked + resumed if < minimum labelled rows. |
| Gate | Candidate evaluated on the most recent unseen labels vs incumbent and baseline, plus probability sanity; pass → atomic pointer swap; fail → incumbent stays. |
| Agent | Rule-based policy loop calling tools FETCH/VALIDATE/DRIFT_CHECK/PREDICT/SUBMIT/RETRAIN; SQLite idempotency store; payload persisted before POST; evidence outbox with deterministic IDs. |
| Services | app (FastAPI :8000 + agent + trainer threads), mlflow, prometheus, grafana, alertmanager; mock-market server in a dev profile. |
| Never abstain for | ordinary uncertainty or drift; abstain only for invalid latest bar / insufficient history. |

## Work order (240 min, clock started ~10:12 PKT)

1. Repo, PLAN, tooling (this commit)
2. Data extraction, validation, DVC v1/v2
3. Features, training, walk-forward evaluation, MLflow, model registry/manifest
4. Market client, mock server, agent loop, idempotent submissions, evidence logs/outbox
5. FastAPI endpoints, Prometheus metrics, drift, retrain + gate
6. Tests (data quality, leakage, contract, duplicates, promotion/fallback)
7. Dockerfile, Compose, Prometheus/Grafana/Alertmanager→Slack, GitHub Actions → GHCR
8. README, DECISIONS, submission.json, challenge.md, fresh-clone verification

## Risks

- Docker Desktop install broken on dev laptop → reinstalling; code/tests progress in a venv meanwhile.
- Slack: own test workspace (instructor emails invited).
- Unknown replay length / price basis / injected faults → scale-free features, snapshot-based drift windows,
  conservative validation, fallback model.

## Evolution

(appended as the build proceeds)

- **~10:50** Docker Desktop install on the laptop was broken (registered but folder missing); winget download stalled
  at 0 bytes on the lab network → installed manually; code + tests developed in a venv meanwhile, CI builds the image.
- **~11:00** Supplied CSV confirmed as multi-ticker dump → extraction script + DVC v1 (≤2017-08-31) / v2 (full).
- **~11:10** Drift thresholds calibrated on history; added 5-bar fast detectors because 20-bar windows react
  too slowly for a possibly short replay.
- **~11:15** Instructor note on missing values: added per-reason data-quality metric and missing-session warnings.
- **~11:25** Agent, API, mock instructor API, 48 tests passing; Compose stack + CI pushed.
- **~11:45** MLflow lineage recorded: initial run on DVC v1, subsequent run on DVC v2 (both gated + promoted);
  fixed an MLflow/Windows console-encoding crash found while doing it (DECISIONS §8).
- **~12:50** Instructor asked for a paste-the-URL page and visible drift/retraining: added the web console,
  `/connect`, `/lifecycle`, `/retrain`.
- **~13:10** Compose stack up (Docker install + slow image pulls cost ~1 h). `make train`/`make test` inside the
  deployment pass; Compose rehearsal via the console found one deadline miss under disk contention → fixed.
- **~13:25** Deployment volume reset to a clean offline state for the real replay; manifest recorded.
- **~13:50** Slack: webhook channel picker failed on the new workspace → added a bot-token transport
  (`chat.postMessage`); real `NvdaServiceDown` firing + resolved delivered to #all-nvda-alerts (evidence/slack/).
- **~14:00** Live URL: Compose stack on the laptop behind a Cloudflare quick tunnel (profile `public`); recorded in
  submission.json. Render was considered and rejected: it runs only the app container (no Prometheus/Alertmanager/
  MLflow), its free disk is ephemeral (idempotency store + evidence lost on restart) and it sleeps when idle.
- **~14:20** Evaluation happens later, so a laptop tunnel is too fragile: added a Render Blueprint (paid plan: no
  sleep, persistent disk at /evidence). The image now bakes in the DVC data-v2 CSV (md5-checked) so it trains a real
  model without the repo checkout; verified standalone (no MLflow, no mounts) → nvda-v1 promoted, tests pass.
- **~14:35** Render service live at https://nvda-21i-0683.onrender.com: trained nvda-v1 on the baked-in data-v2,
  passed the gate, promoted, persisted on the disk; idle until the replay is connected.
