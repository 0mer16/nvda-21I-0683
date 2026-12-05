# Evidence

- `data_snapshots.jsonl` — DVC snapshot v1/v2 hashes (file SHA-256 + DVC md5), source hash.
- `rehearsal/` — full local rehearsal against the student mock (12 events: malformed latest bar at evt-0003 →
  INVALID_DATA abstention; bad older row / duplicate handled; injected 503s retried; volume+volatility shift
  detected at evt-0005 → retrain → gate PASS → nvda-v2 promoted and serving from evt-0006; 54/54 evidence records
  accepted; FINISHED settled 11 matured labels: accuracy 0.636, Brier 0.227 vs baseline 0.237).
  Contains predictions.jsonl, agent_events.jsonl, agent_receipts.jsonl, decisions.jsonl, session_summary.jsonl,
  model_manifest.json, model metadata/promotions and the raw received snapshots.
- `runtime/` — exported from the deployed Compose stack (`make export`).
- `slack/` — redacted Alertmanager → Slack delivery evidence.
