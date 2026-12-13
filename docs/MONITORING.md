# Monitoring and performance

What is measured in production, where to see it, what raises an alert, and what happens next.

## Signals

| Signal | Source | Where to see it |
|---|---|---|
| Structured logs (one JSON object per line: `ts`, `level`, `logger`, `msg` + fields) | `api/observability.py` | `docker logs medvision-prod` |
| Prediction log: case, mode, model version, inference time, input statistics, the 15 probabilities | `data/serving/logs/predictions.jsonl` | input of the drift report and of the performance report |
| Prometheus metrics | `GET /metrics` on each environment | Prometheus :9090, Grafana :3000 |
| Data drift (Evidently `DataDriftPreset` on predicted probabilities, production vs test set) | `scripts/drift_report.py`, Prefect `drift-watch` daily | `data/serving/drift/drift_report.html`, MLflow experiment `cxr-serving` |
| Radiologist decisions (approved unchanged / edited / rejected, edit ratio) | review endpoint | Grafana, `/admin` > Monitoring |
| Serving sessions (one MLflow run per server session, with counts and latencies) | `api/monitoring.py` | MLflow experiment `cxr-serving` |

### Prometheus metrics

| Metric | Type | Labels |
|---|---|---|
| `cxr_http_requests_total`, `cxr_http_request_duration_seconds` | counter, histogram | method, route, status |
| `cxr_predictions_total`, `cxr_prediction_latency_seconds` | counter, histogram | mode |
| `cxr_gradcam_latency_seconds` | histogram | |
| `cxr_findings_total` | counter | finding, status (positive / uncertain / negative) |
| `cxr_input_warnings_total` | counter | images that do not look like a frontal chest X-ray |
| `cxr_reports_total`, `cxr_report_latency_seconds` | counter, histogram | source (llm, llm_after_retry, template_fallback, failed) |
| `cxr_reviews_total` | counter | decision |
| `cxr_rag_questions_total` | counter | refused |
| `cxr_errors_total` | counter | stage |
| `cxr_drift_flag_ratio`, `cxr_drift_mean_flag_ratio`, `cxr_drift_cases` | gauge | finding |
| `cxr_alerts_received_total` | counter | alertname, status |
| `cxr_model_info` | gauge (1) | mode, model, version |

**Flag-rate ratio** (`cxr_drift_flag_ratio`): share of recent images where a finding is flagged, divided by the share
on the test set. It needs no ground truth, so it can be computed live. A ratio of 1 means the model flags this
finding as often as on the test set. A sustained 2 or more over all findings means the incoming images or the
model behave differently.

## Alerts (`deploy/platform/prometheus/alerts.yml`)

| Alert | Condition | Severity | Action |
|---|---|---|---|
| `CXRApiDown` | an environment does not answer for 2 min | critical | check `docker logs`; roll back the image if it started after a deployment |
| `CXRPredictionDrift` | mean flag-rate ratio > 2 on at least 30 recent prod images, for 10 min | warning, `action=retrain` | **automatic**: Alertmanager → `POST /api/alerts` → Prefect `continuous-training` (6 h cooldown) |
| `CXRHighLatency` | inference p95 > 10 s for 10 min | warning | check CPU load; use the fast model |
| `CXRHighErrorRate` | more than 5% of requests fail for 5 min | critical | logs; roll back |
| `CXRReportFallbacks` | more than 20% of draft reports in the last hour used the template fallback, for 15 min | warning | Groq key, quota or network |
| `CXRUnusualInputs` | more than half of the last hour's uploads do not look like frontal chest X-rays, for 15 min | info | user training; check the source of the images |

Alertmanager (`deploy/platform/alertmanager/alertmanager.yml`) groups alerts and sends them to the API webhook.
Firing alerts are visible in the Grafana panel "Alerts" and at `GET /api/alerts`.

## Retraining procedure

1. **Trigger:** drift alert, daily `drift-watch` report, at least 200 newly ingested images, the weekly Kaggle
   schedule, or by hand (Prefect UI or GitHub > Actions > CT).
2. **Train:** fine-tune from `cxr-fast@champion` (local GPU, `dvc repro`, a subset that always contains the new
   images) or a full run on Kaggle.
3. **Evaluate:** the same calibration and decision band as Phase 2, on the same patient-level validation set and
   the official test set.
4. **Register:** new version as `@challenger`; staging serves it automatically.
5. **Gate:** promoted to `@champion` only if validation AUROC ≥ champion + 0.002; production is then redeployed.
   Otherwise the champion stays, and the challenger remains in staging for inspection.
6. **Check after promotion:** Grafana "Served model", "Drift" and "Radiologist decisions" over the next days.
   If they get worse: `python scripts/promote.py rollback --model cxr-fast` then redeploy prod.

## Performance report

```powershell
python scripts/performance_report.py --load 30 --image demo\cxr.png     # load test + report
```

It writes `reports/performance_report.md` with:
- test-set AUROC of the served models;
- load-test latency (p50, p95, throughput);
- traffic and inference latency per model version from the prediction log;
- the last drift result;
- live Prometheus values;
- recent registry versions and aliases.

Reference figures from Phase 2 (NIH test set, 25 596 images, 95% patient-bootstrap CIs in MLflow):

| Model | Mean AUROC, 14 labels |
|---|---|
| Ensemble (densenet121 + efficientnet_v2_s + convnext_tiny, 320 px) | 0.8356 |
| Fast (efficientnet_v2_s, 320 px) | 0.8306 |

Subgroup results (sex, age band, view) are in `docs/MODEL_CARD.md` and in MLflow under `fairness/`.
