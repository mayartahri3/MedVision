# Deployment guide (step by step)

Target: one Windows machine with Docker Desktop (the same steps work on Linux with `deploy/deploy.sh`).
Staging and production run side by side in local Docker; GitHub Actions builds the image and drives the deployment
through a self-hosted runner on this machine.

Secrets never go in git: they live in `deploy/.secrets.env` (git-ignored), in GitHub secrets, or in Kaggle secrets.

## 0. Prerequisites

| Tool | Check |
|---|---|
| Git, Python 3.11, Node.js 18+ | `git --version`, `python --version`, `node --version` |
| Docker Desktop (WSL 2 backend) | `docker compose version` |
| DagsHub account with the repo `MedVision` | token: DagsHub > Settings > Tokens |
| Groq API key (draft reports) | console.groq.com > API keys |
| Kaggle API token (full retraining on Kaggle) | kaggle.com > Settings > Create New Token, save as `%USERPROFILE%\.kaggle\kaggle.json` |

```powershell
pip install -r requirements.txt -r requirements-mlops.txt
```

## 1. Secrets

```powershell
copy deploy\secrets.env.example deploy\.secrets.env
notepad deploy\.secrets.env        # fill MLFLOW_TRACKING_PASSWORD (DagsHub token) and GROQ_API_KEY
```

## 2. Data versioning (DVC remote on DagsHub)

```powershell
dvc remote add -d origin https://dagshub.com/mayartahri3/MedVision.dvc
dvc remote modify origin --local auth basic
dvc remote modify origin --local user mayartahri3
dvc remote modify origin --local password <DagsHub token>     # stored in .dvc/config.local (git-ignored)
dvc push                                                    # after the first `dvc repro` or ingestion
```

## 3. Monitoring and orchestration platform

```powershell
docker compose -f deploy/platform/docker-compose.yml up -d
```

| Service | URL | Login |
|---|---|---|
| Prefect UI | http://localhost:4200 | none |
| Prometheus | http://localhost:9090 | none |
| Alertmanager | http://localhost:9093 | none |
| Grafana | http://localhost:3000 | admin / medvision (dashboard "MedVision production" is pre-loaded) |

Then register the Prefect deployments (keep this window open; it is the worker):

```powershell
$env:PREFECT_API_URL = "http://localhost:4200/api"
python flows/serve.py
```

## 4. Models in the registry

Models are not baked into the image: each container downloads its model from the MLflow registry at start-up
(`@challenger` in staging, `@champion` in production). After the Phase 2 notebooks, check:

```powershell
python scripts/promote.py status
```

`cxr-ensemble@champion` and `cxr-fast@champion` must exist. If not, run the last cells of `notebooks/04_compare_and_ensemble.ipynb`.

## 5. First deployment by hand

```powershell
docker login ghcr.io -u <github user>          # password: a GitHub token with read:packages
.\deploy\deploy.ps1 deploy staging latest      # pull, start on :8001, wait until healthy
.\deploy\deploy.ps1 deploy prod latest         # :8000
.\deploy\deploy.ps1 status
```

Open http://localhost:8000 (reader), http://localhost:8000/docs (Swagger) and http://localhost:8000/metrics.

Before the first CD run there is no image on GHCR yet; build one locally instead:
`docker build -t ghcr.io/mayartahri3/medvision:latest .`

## 6. GitHub Actions

1. Push the repository to GitHub.
2. **Self-hosted runner** (runs the deployments on this machine): repo > Settings > Actions > Runners > New self-hosted runner > Windows.
   Follow the commands shown; when asked for labels, add `medvision`. Start it with `./run.cmd` (as yourself: a service account often cannot reach Docker Desktop).
   The runner deploys from its own checkout, which has no secrets and no reference library and is cleaned before every job.
   Tell it where your project folder is, once, then restart the runner:
   `setx MEDVISION_HOME "C:\path\to\cxr-assistant"`. Secrets, `data/knowledge/index` and the deployment state are read from there.
3. **Environments**: Settings > Environments > create `staging` and `production`.
   In `production` add yourself as *required reviewer*. Every production deployment then waits for your approval.
4. **Package visibility**: after the first CD run, GitHub > Packages > `medvision` > Package settings: link it to the repository.

| Workflow | Trigger | What it does |
|---|---|---|
| `CI` | every push and pull request | ruff, pytest (unit + integration + API latency), dashboard build, promtool/amtool checks, `dvc dag`, Docker build |
| `CD` | CI succeeded on `main`, or by hand | build and push `ghcr.io/<owner>/medvision:sha-<commit>` and `:latest`, deploy staging, smoke test, wait for approval, deploy prod |
| `CD` (by hand, action = rollback) | Actions > CD > Run workflow | `deploy.ps1 rollback <env>`: back to the previous image tag |
| `CT` | Sundays 02:00 UTC, or by hand | starts the Prefect deployments: ingest then train, local retrain, Kaggle retrain, or drift check |

## 7. Continuous training

| Trigger | Path |
|---|---|
| New data | copy a batch to `data/incoming/inbox/<name>/` (CSV in NIH format + images); `ingest-new-data` (hourly) validates, versions with DVC, commits, and retrains when at least 200 images were accepted |
| Drift | Prometheus rule `CXRPredictionDrift` → Alertmanager → `POST /api/alerts` → Prefect `continuous-training/ct-local` (6 h cooldown); also the daily `drift-watch` flow (Evidently) |
| Schedule | `continuous-training/ct-kaggle` every Sunday 01:00 (full run on a Kaggle GPU) |
| By hand | Prefect UI > Deployments > Run, or GitHub > Actions > CT |

The Kaggle path needs, once:
- Kaggle secrets on the notebook `medvision-continuous-training`: `DAGSHUB_TOKEN`, `GITHUB_TOKEN` (if the repo is private);
- in `kaggle/ct/kernel-metadata.json`, replace `PHASE1-NOTEBOOK-SLUG` with the slug of your Phase 1 notebook (its 320 px cache is reused).

Every new model is registered as `@challenger` and deployed to staging. It replaces `@champion` (and production)
only when its validation AUROC is better by at least 0.002 (`params.yaml` > `pipeline.promote`).

## 8. Rollback

| What | Command |
|---|---|
| Application image, production | `.\deploy\deploy.ps1 rollback prod`, or GitHub > Actions > CD > Run workflow (rollback, prod) |
| Model | `python scripts/promote.py rollback --model cxr-fast` (or `cxr-ensemble`), then `.\deploy\deploy.ps1 deploy prod <current tag>` to reload |
| Automatic | a deployment that is not healthy within 5 minutes is rolled back by `deploy.ps1` |

## 9. Training image (optional)

```powershell
docker build -f Dockerfile.train -t medvision-train .
docker run --gpus all --rm -v ${PWD}:/workspace -e CXR_DATA_ROOT=/data -v D:\nih:/data medvision-train   # runs `dvc repro`
```

## Troubleshooting

| Symptom | Fix |
|---|---|
| Container stops at start-up in `fetch_serving_models` (`docker logs medvision-prod`) | the alias is missing in the registry, or the DagsHub token is wrong: `python scripts/promote.py status` |
| Prometheus target `host.docker.internal:8000` down | the app is not running, or Docker Desktop's "Add the *.docker.internal names" option is off |
| Alerts arrive but no retraining starts (`/api/alerts` shows `"started": false`) | the Prefect server or `flows/serve.py` is not running, or a retraining was started less than 6 h ago (`CXR_CT_COOLDOWN_H`) |
| `dvc push` 401 | redo the `--local` credentials in step 2 |
| CD waits forever at prod | approve it: Actions > the run > Review deployments |
