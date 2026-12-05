# Slack delivery evidence (Alertmanager → #all-nvda-alerts)

Real end-to-end delivery through the deployed Compose stack, not a direct API post:
the app container was stopped for ~1.5 min, Prometheus fired `NvdaServiceDown` (`up{job="nvda-app"} == 0` for 1m,
started 2026-12-05T08:48:49.520Z), Alertmanager posted it to Slack, the app was started again and the RESOLVED message followed.

- `alertmanager_alerts_firing.json`: the alert as Alertmanager held it (labels, annotations, receiver `slack`).
- `alertmanager_notification_metrics.txt`: `alertmanager_notifications_total{integration="slack"} 2`
  (firing + resolved), every `*_failed_total` = 0.
- `alertmanager.log`: container log (config loaded from /tmp/am.yml; no secrets in it).

Transport: Slack bot token (scope `chat:write`) → `chat.postMessage`, kept only in the gitignored `.env`
and written to /tmp inside the container at start (`monitoring/alertmanager/alertmanager.bot.yml`). The incoming-webhook
variant (`alertmanager.yml`) is used instead when only `SLACK_WEBHOOK_URL` is set.
