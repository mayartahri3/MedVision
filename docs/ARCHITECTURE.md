# MedVision architecture

MedVision is a chest X-ray decision-support prototype (research use only, not a medical device).
This page shows how data, training, serving and monitoring fit together, and which tool covers
each requirement of the MLOps specification.

## Overview

```mermaid
flowchart LR
  subgraph DATA["Data"]
    NIH[(NIH ChestX-ray14<br/>Kaggle)]
    INBOX[/data/incoming/inbox/<br/>new labelled batches/]
    DVCR[(DVC remote<br/>DagsHub)]
  end

  subgraph PIPE["Training pipeline (DVC: dvc.yaml + params.yaml)"]
    P[prepare<br/>patient-level splits<br/>+ accepted new images] --> C[cache<br/>320 px images]
    C --> T[train<br/>densenet / efficientnet / convnext]
    T --> E[evaluate<br/>Platt calibration<br/>decision band, AUROC CI]
    E --> R[register<br/>challenger + quality gate]
  end

  subgraph ML["MLflow on DagsHub"]
    RUNS[(Experiments<br/>runs, metrics, figures)]
    REG[(Model Registry<br/>cxr-ensemble, cxr-fast<br/>@champion / @challenger)]
  end

  subgraph ORCH["Prefect (orchestration)"]
    F1[ingest-new-data<br/>hourly]
    F2[continuous-training<br/>local GPU or Kaggle GPU]
    F3[drift-watch<br/>daily]
    F4[model-health<br/>every 15 min]
  end

  subgraph CICD["GitHub Actions"]
    CI[CI: ruff, pytest,<br/>dashboard build,<br/>promtool, docker build]
    CD[CD: build, push to GHCR,<br/>staging, approval, prod]
    CT[CT: start Prefect flows]
  end

  subgraph RUN["Local Docker"]
    STG[staging :8001<br/>serves @challenger]
    PRD[prod :8000<br/>serves @champion]
  end

  subgraph MON["Monitoring"]
    PROM[Prometheus :9090]
    AM[Alertmanager :9093]
    GRAF[Grafana :3000]
    EVI[Evidently<br/>drift report]
  end

  NIH --> P
  INBOX --> F1 -->|validate, dvc add, git commit| DVCR
  F1 -->|enough new images| F2
  F2 -->|dvc repro| P
  T & E --> RUNS
  R --> REG
  REG -->|alias at start-up| STG & PRD
  CI --> CD -->|image ghcr.io/.../medvision| STG --> PRD
  CT --> F2
  PRD & STG -->|/metrics| PROM --> GRAF
  PROM -->|alert rules| AM -->|webhook /api/alerts| PRD
  PRD -->|drift alert: start flow| F2
  F3 --> EVI --> RUNS
  F3 -->|drift detected| F2
  F2 -->|promoted| PRD
```

## Components

| Layer | What | Where |
|---|---|---|
| Data | NIH ChestX-ray14 (112 120 frontal images, 30 805 patients), patient-level train/val/test split | `scripts/prepare_data.py` |
| Data ingestion | New labelled batches validated (schema, labels, view, duplicates, patient leakage, readable image) | `src/cxr/data/ingest.py` |
| Data versioning | DVC: pipeline outputs and `data/incoming/images` (new images), remote on DagsHub | `dvc.yaml`, `params.yaml` |
| Training | PyTorch, 3 backbones at 320 px, calibrated per label; ensemble of the 3 | `scripts/train.py`, `scripts/evaluate.py` |
| Tracking | MLflow on DagsHub: params, metrics, curves, per-label figures, fairness, model card | `src/cxr/tracking.py` |
| Registry | `cxr-ensemble` and `cxr-fast`, aliases `@champion` (prod) and `@challenger` (staging) | `src/cxr/registry.py`, `scripts/promote.py` |
| Serving | FastAPI (Swagger at `/docs`) + React reader; Grad-CAM; LLM draft report (Groq) with guardrails; cited reference answers (RAG) | `api/`, `frontend/` |
| Orchestration | Prefect 3 flows and schedules | `flows/` |
| CI/CD/CT | GitHub Actions | `.github/workflows/` |
| Deployment | Docker images on GHCR, local Docker environments, deploy and rollback scripts | `Dockerfile`, `deploy/` |
| Monitoring | JSON logs, prediction log, Prometheus metrics, Grafana dashboard, Alertmanager, Evidently drift | `api/observability.py`, `deploy/platform/`, `scripts/drift_report.py` |

## Environments

| Environment | How it runs | Model served | Port |
|---|---|---|---|
| dev | `uvicorn api.main:app --reload` + `npm run dev` | local `models/` | 8000 / 5173 |
| staging | Docker, `deploy/deploy.ps1 deploy staging <tag>` | registry alias `@challenger` (falls back to `@champion`) | 8001 |
| prod | Docker, after manual approval in GitHub (`production` environment) | registry alias `@champion` | 8000 |

The image is the same in staging and prod; only the model alias and port differ (`deploy/env/*.env`).
So a code change and a model change can be shipped and rolled back independently:

- **code rollback:** `deploy/deploy.ps1 rollback prod` restarts the previous image tag (also automatic if a new image is not healthy within 5 minutes);
- **model rollback:** `python scripts/promote.py rollback --model cxr-fast` moves `@champion` back to the previous version, then restart prod.

## Continuous training loop

1. New labelled images are dropped in `data/incoming/inbox/<batch>/` (NIH CSV format + images).
2. `ingest-new-data` (hourly) validates them, moves accepted images to `data/incoming/images/`,
   versions them with DVC and commits `images.dvc`, `accepted.csv` and the batch report to git.
3. With at least `min_new_images` accepted (or on a drift alert, a schedule, or a manual run), `continuous-training` starts:
   - **local** (GTX 1650): `params.yaml` gets `init_from: champion` with a few epochs on a subset that always contains the new images, then `dvc repro`, and the run (`params.yaml`, `dvc.lock`) is committed;
   - **Kaggle** (full GPU run): the kernel `kaggle/ct` is pushed with the Kaggle API and polled.
4. The new model is registered as `@challenger`; staging is redeployed with it.
5. Quality gate: promoted to `@champion` only if validation AUROC beats the champion by `min_gain` (0.002). Production is then redeployed.

Why no cross-validation: each of the 3 backbones takes hours of Kaggle GPU time per training run,
and K-fold would multiply that by K. A patient-level hold-out validation set (10%) with bootstrap
confidence intervals on the official NIH test list (25 596 images, patient-disjoint) gives the
uncertainty estimate instead.
