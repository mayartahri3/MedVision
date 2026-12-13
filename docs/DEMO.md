# Live demo: 10 minutes

Ingestion → training → deployment → prediction → monitoring, on one Windows machine (GTX 1650).
The full NIH dataset stays on Kaggle; the local machine holds a subset (enough for a quick retrain).

## Preparation (the day before, about 1 hour)

1. **Local data subset.** Download `Data_Entry_2017.csv`, `train_val_list.txt`, `test_list.txt` and one or two
   image folders (`images_001`, `images_002`, about 10 000 images) from Kaggle `nih-chest-xrays/data`.
   Set `$env:CXR_DATA_ROOT` to that folder. Images missing locally are ignored by `prepare`.
2. **Future-data pool.** In `params.yaml`, set `ingest.reserve_fraction: 0.05`. Then run:
   ```powershell
   dvc repro prepare cache
   git add params.yaml dvc.lock; git commit -m "demo: hold out a future-data pool"
   ```
3. **Quick-retrain settings** (about 4 min on a GTX 1650). In `flows/serve.py`, set the `ct-local` parameters to `epochs: 1, subset: 1500`.
4. **Platform up:**
   ```powershell
   docker compose -f deploy/platform/docker-compose.yml up -d
   ```
   Then, in a separate window:
   ```powershell
   $env:PREFECT_API_URL="http://localhost:4200/api"; python flows/serve.py
   ```
5. **Both environments deployed:**
   ```powershell
   .\deploy\deploy.ps1 deploy staging latest; .\deploy\deploy.ps1 deploy prod latest
   ```
6. **Some traffic for the dashboards:**
   ```powershell
   python scripts/performance_report.py --load 30 --image demo\cxr.png
   ```
7. **Browser tabs, in this order:**
   - GitHub Actions;
   - Prefect http://localhost:4200;
   - MLflow (DagsHub > Experiments);
   - MedVision prod http://localhost:8000;
   - Swagger http://localhost:8000/docs;
   - Grafana http://localhost:3000;
   - Prometheus alerts http://localhost:9090/alerts.
8. **Rehearse once, and record a backup video** in case the network fails.

## Script

| Time | Step | What to show | What to say |
|---|---|---|---|
| 0:00–1:00 | Architecture | `docs/ARCHITECTURE.md` diagram | One sentence per block: DVC data and pipeline, MLflow tracking and registry, Prefect orchestration, GitHub Actions CI/CD/CT, Docker staging and prod, Prometheus, Grafana and Evidently. |
| 1:00–2:30 | **Ingestion** | `python scripts/make_demo_batch.py --n 300 --bad`, then Prefect > `ingest-new-data` > Run (parameter `min_new_images=100`) | The batch report artifact in Prefect: 300 accepted, 3 rejected with reasons (unknown label, lateral view, patient of the test set). `git log -1`: commit "data: ingest …" with `images.dvc`. Data is versioned. |
| 2:30–5:00 | **Training** | The flow continues into `continuous-training`; open the flow run graph | `dvc repro` reruns only the stages whose inputs changed. Meanwhile show MLflow: the new run `efficientnet_v2_s_320-ct-…` with params, curves, per-label figures, and the tag `trigger`. |
| 5:00–6:30 | **Registry and deployment** | MLflow > Models > `cxr-fast`: new version `@challenger`; Prefect markdown artifact with the quality gate result | Staging redeployed with the challenger (http://localhost:8001). The gate decides about production: promoted only if validation AUROC beats the champion by 0.002. Show `python scripts/promote.py status`. |
| 6:30–7:30 | CI/CD | GitHub Actions: last CI run (lint, tests including API latency, promtool, docker build) and CD run (GHCR push, staging, approval, prod) | A code change goes through CD, a model change through the registry. Both can be rolled back: `deploy.ps1 rollback prod` and `promote.py rollback`. |
| 7:30–8:30 | **Prediction** | MedVision prod: upload an X-ray, press a finding to see where the AI looked, show the draft report and a cited question; then Swagger `POST /api/cases` | The same API serves the interface and other systems. |
| 8:30–10:00 | **Monitoring** | Grafana "MedVision production": images read, read time, drift by finding, radiologist decisions, alerts. Then `data/serving/drift/drift_report.html` (Evidently). | Explain the drift alert loop: Prometheus rule → Alertmanager → `/api/alerts` → Prefect retraining. Optionally fire it live (see below). |

## Firing the drift alert by hand

```powershell
$body = '{"status":"firing","alerts":[{"status":"firing","labels":{"alertname":"CXRPredictionDrift","severity":"warning","action":"retrain"},"annotations":{"summary":"demo"}}]}'
Invoke-RestMethod -Method Post http://localhost:8000/api/alerts -ContentType application/json -Body $body
```

The answer includes `"retraining": {"started": true, "flow_run": "..."}`, and the run appears in Prefect.
The cooldown is 6 hours. To repeat it: `docker exec medvision-prod rm data/serving/last_retraining_trigger.json`.

## If something goes wrong

| Problem | Fallback |
|---|---|
| Training takes too long | Show the run from the rehearsal in MLflow and Prefect, and keep going |
| No network (DagsHub, GHCR) | Show the rehearsal recording; prod keeps serving its cached model |
| The challenger fails the gate | That is the gate working. Show the reason, then `promote.py promote --model cxr-fast --force` only to demonstrate promotion |

Note: in a quick local run, validation uses the patients available on this machine, while the champion was
measured on the full validation set. The local gate result is for demonstration; promotion decisions use the full
Kaggle run.
