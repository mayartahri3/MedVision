# CXR Assistant: AI decision support for chest X-ray reading

> ⚠️ **Research prototype, not a medical device.** Outputs are suggestions that a
> qualified radiologist must review. Not for clinical use.

Multi-label chest X-ray classification (DenseNet / ViT), Grad-CAM explanations, LLM-drafted
preliminary reports with uncertainty warnings, a RAG medical-knowledge assistant, and a
radiologist dashboard with human validation.

See [`docs/SCOPE.md`](docs/SCOPE.md) for scope, label decisions and success criteria.

## Roadmap
| Phase | Steps | Status |
|---|---|---|
| 1. Foundations | 1 Scope & setup · 2 Data & EDA · 3 Preprocessing | ✅ code ready |
| 2. Model | 4 Training · 5 Evaluation & calibration · 6 Grad-CAM, multi-model experiments | ✅ baseline trained (test AUROC 0.8075); experiments ready |
| 3. Generative AI | 7 Report generation · 8 RAG assistant | ✅ evaluated (0 final guardrail violations, RAG citation validity 1.0) |
| 4. Application | 9 FastAPI + React workstation, human validation, MLflow registry + serving monitoring | ✅ |
| 5. Delivery | 10 Model card, fairness · MLOps: DVC pipeline, registry promotion, Prefect, CI/CD/CT, monitoring | ✅ |

## Repository layout
```
configs/config.yaml        all paths, labels, split and augmentation settings
docs/SCOPE.md              scope, disclaimer, label decisions, targets
src/cxr/config.py          config loader (+ CXR_DATA_ROOT / CXR_CACHE_ROOT env overrides)
src/cxr/data/io.py         DICOM / PNG / JPG reader -> float [0,1]
src/cxr/data/labels.py     NIH label parsing, derived Lung_Opacity, pos_weight
src/cxr/data/split.py      patient-level split + leakage assertion
src/cxr/data/transforms.py MONAI pipelines (no flips), ImageNet / torchxrayvision normalisation
src/cxr/data/dataset.py    Dataset + DataLoader factory
scripts/prepare_data.py    builds data/processed/splits.csv and pos_weight.csv
scripts/resize_cache.py    1024 px -> 320 px image cache
scripts/eda.py             figures + eda_summary.md in reports/figures/
scripts/check_pipeline.py  batch sanity checks + augmentation grid
scripts/make_synthetic.py  tiny fake dataset to test everything offline
notebooks/01_phase1_kaggle.ipynb   run Phase 1 on Kaggle
src/cxr/models/factory.py  DenseNet-121 / EfficientNet-B0 / ResNet-50, checkpoint I/O
src/cxr/metrics.py         AUROC, patient-bootstrap CIs, Platt calibration, ECE, operating points
src/cxr/explain/gradcam.py hook-free Grad-CAM + heatmap overlay
src/cxr/inference.py       Predictor: image -> calibrated findings + status + heatmaps (used by API/report)
src/cxr/tracking.py        MLflow tracing: run per experiment, tags, params, dataset, system metrics, model
scripts/link_phase1.py     attach Phase 1 output (splits + cache) in a new Kaggle session
configs/experiments.yaml   model experiments (overrides of config.yaml)
src/cxr/evaluation.py      evaluation core: TTA, calibration, uncertainty band, report, figures
scripts/train.py           Step 4 - train one experiment (cosine/EMA/label smoothing), full MLflow trace
scripts/evaluate.py        Step 5 - test evaluation logged into the experiment's run
scripts/gradcam_eval.py    Step 6 - pointing game on NIH boxes, logged into the same run
scripts/ensemble.py        ensemble of evaluated experiments (from MLflow, no GPU)
scripts/compare_runs.py    leaderboard + charts as a "model-comparison" MLflow run
notebooks/03_experiments_kaggle.ipynb   one experiment per Kaggle commit (GPU)
notebooks/04_compare_and_ensemble.ipynb ensemble + comparison (CPU)
src/cxr/llm.py             OpenAI-compatible client (Groq default, OpenAI, Ollama) + offline mock
src/cxr/report/            case builder, prompt, guardrails, deterministic template, generator
src/cxr/rag/               ingestion (NCBI / local files), chunking, hybrid index, cited assistant
data/knowledge/sources.yaml  trusted sources (StatPearls, CC BY-NC-ND 4.0) with label coverage
data/knowledge/qa_eval.yaml  RAG evaluation questions (in-scope + out-of-scope)
scripts/build_knowledge_base.py  Step 8a - ingest + index, logged to MLflow
scripts/rag_eval.py        Step 8b - retrieval ablation, relevance gate, cited answers
scripts/report_eval.py     Step 7b - guardrail violations, fallbacks, agreement with ground truth
scripts/demo_report.py     one X-ray end to end: prediction, heatmaps, report, cited Q&A
notebooks/05_phase3_genai.ipynb  Phase 3 on Kaggle (CPU)
src/cxr/serving/predictor.py  serving predictor: ensemble or single model, exactly as evaluated
scripts/fetch_serving_models.py  download the served models (registry alias, else runs) into models/
scripts/register_models.py  register ensemble + fast as MLflow pyfunc models, set the champion alias
scripts/enrich_runs.py     backfill run descriptions + per-label figures on existing MLflow runs
src/cxr/run_report.py      run description, per-label figures, metrics table (used by evaluate too)
src/cxr/serving/mlflow_model.py  the serving bundle as an MLflow pyfunc model
api/monitoring.py          serving monitoring: MLflow run per session + /api/monitoring
api/                       FastAPI backend (main.py routes, service.py logic, db.py SQLite store)
frontend/                  React + TypeScript dashboard (Vite)
Dockerfile, docker-compose.yml  one container: API + built dashboard
tests/                     pytest: unit, integration, API latency, MLOps

params.yaml, dvc.yaml      DVC pipeline: prepare -> cache -> train -> evaluate -> register
scripts/pipeline.py        the pipeline stages (outputs in artifacts/)
src/cxr/data/ingest.py     validation of new labelled batches (schema, labels, view, duplicates, leakage)
src/cxr/registry.py        quality gate, promotion, rollback (MLflow aliases)
scripts/promote.py         status / gate / promote / rollback from the command line
scripts/drift_report.py    Evidently drift report: production predictions vs test set
scripts/performance_report.py  monitoring and performance report (+ load test)
scripts/make_demo_batch.py "new" labelled batch from the held-out pool (demo)
api/observability.py       JSON logs, prediction log, Prometheus metrics
flows/                     Prefect flows (ingestion, continuous training, drift watch, health) + schedules
kaggle/ct/                 Kaggle kernel for full continuous-training runs on GPU
Dockerfile.train           training image (CUDA, runs `dvc repro`)
deploy/                    staging/prod compose, deploy + rollback scripts, monitoring platform
.github/workflows/         CI, CD, CT
```

## Quick start

### A. Test locally in 2 minutes (no download)
```bash
conda create -n cxr python=3.11 -y && conda activate cxr
pip install torch --index-url https://download.pytorch.org/whl/cu121   # GTX 1650 OK
pip install -r requirements.txt
pytest -q

python scripts/make_synthetic.py --out data/synthetic --n 400
# Windows PowerShell:  $env:CXR_DATA_ROOT="data/synthetic"; $env:CXR_CACHE_ROOT="data/synthetic_cache"
# Linux/macOS:         export CXR_DATA_ROOT=data/synthetic CXR_CACHE_ROOT=data/synthetic_cache
python scripts/prepare_data.py
python scripts/resize_cache.py
python scripts/eda.py
python scripts/check_pipeline.py --subset 64 --workers 0
```

### B. Real data on Kaggle
Open `notebooks/01_phase1_kaggle.ipynb` on Kaggle, attach the dataset `nih-chest-xrays/data`,
and run all cells. Default paths in `config.yaml` already point to Kaggle.

## Phase 2: model experiments (Steps 4–6)

Several models are trained and compared. Every experiment is defined in
`configs/experiments.yaml` and becomes **one MLflow run** holding its whole trace.

| Experiment | Purpose |
|---|---|
| `densenet121_224` | baseline (CheXNet-style) |
| `densenet121_320` | + higher resolution + modern recipe (cosine LR with warm-up, label smoothing, EMA) |
| `convnext_tiny_320` | modern CNN backbone |
| `efficientnet_v2_s_320` | efficient backbone |
| `*_320_short` | same models with a cosine schedule fitted to the convergence speed (ablation) |
| `ensemble-…` | mean of the members' logits (`scripts/ensemble.py`, no GPU) |

**Results so far (official NIH test set, 14 labels)**

| Model | Test mean AUROC | Grad-CAM pointing (centre baseline 0.229) |
|---|---|---|
| DenseNet-121, 224 px (first run) | 0.8075 | 0.355 |
| DenseNet-121, 320 px | 0.8285 | – |
| EfficientNetV2-S, 320 px | **0.8306** | **0.555** |

Reference: the DNetLoc paper reports 0.807 on the same official split. The 320 px runs peaked around
epoch 4 while the 12-epoch cosine LR was still about 80% of its maximum, which motivates the `_short` variants.

**Workflow**
1. `notebooks/03_experiments_kaggle.ipynb`: set `EXPERIMENT`, then Save & Run All (one commit per model).
   It runs `link_phase1.py` → `train.py` → `evaluate.py` → `gradcam_eval.py`, all logging into the same run.
2. `notebooks/04_compare_and_ensemble.ipynb` (CPU): `ensemble.py` + `compare_runs.py` → leaderboard run.

**What each MLflow run contains**

| Category | Logged |
|---|---|
| Reproducibility | resolved config (YAML), every hyper-parameter, git commit/branch, platform, GPU, torch version, train/val dataset digests |
| Training | per-epoch train/val loss, LR, val AUROC (mean + 15 labels), step loss, GPU/CPU/RAM usage, training curves, history.csv |
| Model | best checkpoint, PyTorch model with input/output signature (optional Model Registry) |
| Evaluation | test AUROC (mean, per label, 95% patient-bootstrap CI), AUPRC, TTA vs no-TTA, calibration error raw→calibrated, decision metrics, status distribution, uncertain labels per image, PA vs AP, band-width sweep, `calibration.json`, logits |
| Explainability | Grad-CAM pointing accuracy vs centre baseline (overall and per label), energy-in-box, gallery; **thorax check**: share of heatmap energy inside lungs/heart/mediastinum/diaphragm per label, plus the worst outliers (shoulders, neck, markers) |

**Model selection is done on validation AUROC**, never test AUROC. Test results are reported for
every model, but choosing by test score would leak the test set into the decision.

**Decision policy** (fitted on validation, per label): `p < t_low` → negative (t_low keeps 90% of
positives), `p ≥ t_high` → positive (90% specificity), otherwise uncertain. For the weak labels
(Pneumonia, Lung Opacity, Infiltration) specificity is lowered to 75%: same rule-out safety, but more
"positive" calls (reviewed by the radiologist anyway) and a smaller uncertain zone. Labels with fewer than
100 validation positives (Hernia) are flagged `low_support`. All of it lives in `config.yaml → eval`, and
`band_sweep_val.csv` justifies the targets.

**Changing the policy needs no GPU:** `python scripts/evaluate.py --experiment X --from-logits` re-applies
it to the saved logits and updates the model's MLflow run (notebook 04 does it for every model).

**Grad-CAM on an already-trained model:** `gradcam_eval.py --experiment X` downloads `best.pt` and
`calibration.json` from the model's MLflow run if they're not local (notebook 03, `MODE = "explain_only"`).
The heatmap is never masked in the UI. If the model looks at the shoulder, the radiologist should see it.

**Local use (Windows, GTX 1650 4 GB):**
```powershell
$env:CXR_WORK_DIR="D:/cxr_work"
python scripts/train.py --experiment densenet121_224 --batch-size 8 --workers 2
```
Inference with any trained experiment (download `best.pt` + `calibration.json` from its MLflow run):
```python
from cxr.inference import Predictor
p = Predictor("best.pt", "calibration.json")      # applies TTA automatically if it was used in evaluation
result = p.predict("some_xray.png")               # findings + status + heatmaps
```

## Phase 3: generative AI (Steps 7–8)

**Report generator: the LLM writes prose, never the facts.** The model output becomes a structured
*case*: positive / uncertain / negative findings, calibrated probabilities, Grad-CAM attention region
(in patient orientation) and per-label reliability. The LLM (Groq `openai/gpt-oss-120b`; Groq retired
`llama-3.3-70b-versatile` in August 2026) drafts the findings and impression as JSON. Prompt v2 gives each finding its dataset baseline rate, because
calibrated probabilities of rare findings are small: a flagged Edema at 0.08 is about 4× its 0.02 baseline.
Guardrails then check:

| Check | Catches |
|---|---|
| unsupported_finding | a finding the classifier did not flag (hallucination) |
| omitted_finding | a flagged finding left out, or only mentioned negatively |
| downgraded_finding | a flagged finding described as "unlikely" / "limited evidence" (seen with prompt v1 on rare findings) |
| missing_hedge | an *uncertain* finding stated without hedging |
| wrong_probability | any number that is not a case probability |
| unsupported_location | left/right claims not backed by the Grad-CAM attention side |
| forbidden_content | treatment, medication, procedures, "confirmed"/"definitely" |
| bad_recommendation | recommendations outside the allowed list |

On failure: one corrective retry, then a **deterministic template** that always passes. The
uncertainty warnings, limitations and disclaimer are never LLM-written. Every generation (case, prompt
version, raw drafts, violations, final report) is saved in `reports.jsonl` and logged to MLflow.

**Knowledge assistant (RAG).** 13 open sources (StatPearls via NCBI Bookshelf, CC BY-NC-ND 4.0, plus an
IDKD chest-radiograph chapter) covering 13 of the 15 findings (gaps: Infiltration, Pleural thickening).
Section-aware chunks, hybrid retrieval (BGE embeddings + TF-IDF with reciprocal rank fusion), then:
- **relevance gate**: nothing relevant enough → refusal, no LLM call
- **mandatory citations**: every sentence cites a source `[n]`; invalid or missing citations get one retry,
  then the assistant shows the sources instead of an unverified answer
- **case-aware**: "what does this finding mean?" retrieves on the case's flagged findings

**Run it (CPU is enough, locally or on Kaggle):**
```powershell
$env:GROQ_API_KEY="..."              # free key: console.groq.com
python scripts/build_knowledge_base.py
python scripts/rag_eval.py
python scripts/report_eval.py --experiment efficientnet_v2_s_320 --n 60
python scripts/demo_report.py --image some_xray.png --experiment efficientnet_v2_s_320 --ask "What does this finding mean?"
```
Set `llm.provider: mock` in `config.yaml` to run everything offline (deterministic answers).

## Phase 4: application (Step 9)

A reading workstation for one radiologist: **FastAPI** backend + **React** dashboard, one process.

```
Browser (React)  --->  FastAPI  --->  ServingPredictor (ensemble | fast)  -> findings + Grad-CAM
                          |------->  ReportGenerator (LLM + guardrails, background thread)
                          |------->  KnowledgeAssistant (RAG, cited)
                          '------->  SQLite: cases, reports, radiologist reviews, questions
```

**Radiologist interface (MedVision)**: a dark reading room with frosted-glass panels, in clinical language only.
- *Reading screen*: the X-ray fills the centre, a scan line sweeps across it when a study opens, and the AI's
  attention appears as a highlight with a glass note pinned where it looked most.
  "Press a finding to see where the AI looked": each finding moves the highlight and the note.
- *Findings are grouped the way a report is written*: lung opacity, consolidation, infiltrate and pneumonia
  become one "Airspace opacity" finding (with the note that a radiograph alone cannot tell them apart);
  nodule and mass become "Nodule or mass". Each shows a likelihood word (Likely, Possible, Not suggested), its
  probability, and how unusual that is ("28× a typical X-ray"), so a calibrated 12% for a rare label is not misread.
  Findings not suggested stay behind "Show all".
- *Image check*: images unlike the NIH training data (JPG screenshots, colour figures, low resolution, cropped,
  or many findings flagged at once) get a warning that the suggestions may be less reliable, with the reasons.
- *Report* tab: sign, edit, discard or redraft; *References* tab: cited answers. Side rail: case queue with
  thumbnails and status; *Worklist* page with filters.
- Model metrics and monitoring are kept out of the radiologist's view: they live on the `/admin` page
  (link at the bottom of the rail) for the team and the project defense.

**What the radiologist does**
1. Drops an X-ray (PNG, JPG or DICOM) and chooses Thorough (ensemble) or Quick (single network).
   The viewer zooms (wheel), pans (drag), adjusts brightness / contrast and inverts.
2. Presses each suggested finding to check where the AI looked.
3. Reviews the draft report, edits it if needed, and signs or discards it. Decisions feed the monitoring.

**Serving modes**: `ensemble` = the model selected in Phase 2 (densenet121 + efficientnet_v2_s + convnext_tiny,
test AUROC 0.836); `fast` = efficientnet_v2_s_320 alone. Both reproduce the evaluated pipeline exactly
(same preprocessing, TTA flag, ensemble Platt calibration and decision band).

**API** (interactive docs at `http://localhost:8000/docs`)

| Method | Route | Purpose |
|---|---|---|
| GET | `/health`, `/api/models` | status, models, LLM and knowledge base |
| POST | `/api/cases` | upload an image (`file`, `mode`): findings + heatmaps; report queued |
| GET | `/api/cases`, `/api/cases/{id}` | worklist, full case (findings, report, reviews, questions) |
| GET | `/api/cases/{id}/image`, `/heatmaps/{label}` | display image, RGBA Grad-CAM layer |
| POST | `/api/cases/{id}/report` | write a new draft |
| POST | `/api/cases/{id}/review` | `approved` / `edited` (+ final text) / `rejected` |
| POST | `/api/cases/{id}/ask`, `/api/ask` | cited question answering |
| GET | `/api/stats`, `/api/feedback.csv` | human-validation metrics and export |

### Run it on Windows (local)

```powershell
# 1. models: download the selected ensemble + fast model from DagsHub MLflow (once)
$env:MLFLOW_TRACKING_URI="https://dagshub.com/mayartahri3/MedVision.mlflow"
$env:MLFLOW_TRACKING_USERNAME="mayartahri3"
$env:MLFLOW_TRACKING_PASSWORD="<dagshub token>"
pip install fastapi "uvicorn[standard]" python-multipart httpx
python scripts/fetch_serving_models.py            # -> models/ensemble, models/fast

# 2. knowledge base (once): put the saved StatPearls pages in data/knowledge/raw/, then
python scripts/build_knowledge_base.py

# 3. dashboard build (once, needs Node.js 18+)
cd frontend; npm install; npm run build; cd ..

# 4. run
$env:GROQ_API_KEY="<key>"
uvicorn api.main:app --port 8000                  # open http://localhost:8000
```
Without `GROQ_API_KEY` the app still works: reports use the deterministic template and the
reference assistant is disabled. Use `llm.provider: mock` in the config for an offline demo.

**Developing the dashboard**: run the API as above, then `cd frontend; npm run dev` and open
`http://localhost:5173` (hot reload, API calls proxied to port 8000).

### Run it with Docker
After steps 1 and 2 above: `docker compose up --build`, then open `http://localhost:8000`.
Models and the knowledge index are mounted read-only; cases and reviews persist in `data/serving/`.

### Human validation as an evaluation
Each review stores the AI draft, the final text and the **edit ratio** (1 - text similarity).
`/api/feedback.csv` gives the approval rate and edit distribution per case, to report alongside AUROC:
how often a radiologist accepts the draft unchanged and how much they rewrite when they don't.

## MLflow: what is tracked, end to end

| Where in MLflow | What | Written by |
|---|---|---|
| Experiment `cxr-assistant`, one run per model | params, training curves, system metrics, dataset, checkpoint, test evaluation, Grad-CAM pointing game | train / evaluate / gradcam_eval |
| ... same runs, run page | **description** (summary table, focus findings, strongest/weakest), `eval/figures/` ROC, PR, calibration, confusion and score distributions for **every** finding, `eval/metrics_table.json` | evaluate (new runs), `enrich_runs.py` (existing runs) |
| ensemble and `model-comparison` runs | ensemble metrics, leaderboard, selected model (chosen on validation) | ensemble / compare_runs |
| Model Registry `cxr-ensemble`, `cxr-fast` | versioned pyfunc models (all checkpoints + calibration + metrics + code), tags with test/val AUROC, alias `champion` | `register_models.py` |
| Experiment `cxr-serving`, one run per server session | latency, findings per image, input intensity, flag rate per finding vs test set (drift), report fallbacks, guardrail violations, review decisions and edit ratio, RAG refusals; `monitoring/flag_rates.csv` snapshots | the API (background thread) |

```powershell
python scripts/enrich_runs.py          # once: richer pages for the runs already on DagsHub
python scripts/register_models.py      # once per model choice: registry versions + @champion
python scripts/fetch_serving_models.py # the app then serves models:/cxr-ensemble@champion
```
Promote a candidate: register it with `--alias challenger`, compare it on the Models page, move `champion`
to it in the MLflow UI (Models → cxr-ensemble → version → aliases) and fetch again. Roll back the same way.
Anyone can also run a registered model outside the app:
`mlflow.pyfunc.load_model("models:/cxr-ensemble@champion").predict(pd.DataFrame({"image_path": [...]}))`.

Serving monitoring logs to `MLFLOW_TRACKING_URI` when it is set (DagsHub), otherwise to
`data/serving/mlflow.db` (`mlflow ui --backend-store-uri sqlite:///data/serving/mlflow.db`). Turn it off with
`serving.monitoring.enabled: false`.

## Step 10: model card and subgroup analysis

```powershell
python scripts/fairness.py      # AUROC, sensitivity, specificity by sex, age band and view (+ CIs), logged to fairness/
python scripts/model_card.py    # docs/MODEL_CARD.md from MLflow, logged to model_card/
```
Run them on Kaggle (last cells of notebook 04) or locally with the DagsHub variables set and `splits.csv` available.

## MLOps

| Requirement | Implementation |
|---|---|
| Code versioning | Git; commits by the flows are plain (`data: ingest …`, `train: continuous training …`) |
| Data versioning | DVC pipeline `dvc.yaml` + `params.yaml`; new images in `data/incoming/images` (DVC); remote on DagsHub |
| Experiment tracking | MLflow on DagsHub: params, metrics, curves, per-label figures, datasets, system metrics, fairness, model card |
| Model registry | `cxr-ensemble`, `cxr-fast` with aliases `@challenger` (staging) and `@champion` (prod); quality gate, promotion, rollback |
| Training environment | `Dockerfile.train` (CUDA); Kaggle kernels for full runs |
| Tests | `pytest`: unit, integration (API with a tiny model), API latency, ingestion, registry, drift, logs (73 tests) |
| Serving | FastAPI with Swagger (`/docs`), multi-stage Docker image (non-root, health check) |
| Orchestration | Prefect 3: `ingest-new-data` hourly, `drift-watch` daily, `model-health` every 15 min, `continuous-training` local or Kaggle |
| CI | GitHub Actions `ci.yml`: ruff, pytest, dashboard build, promtool / amtool, `dvc dag`, Docker build |
| CD | `cd.yml`: image to GHCR, staging, smoke test, approval, production; rollback by hand |
| CT | new data, drift alert, schedule or by hand → retrain → challenger → gate → promotion (`ct.yml`, Prefect, Alertmanager) |
| Environments | dev (local), staging :8001, prod :8000 (local Docker) |
| Monitoring | JSON logs, prediction log, Prometheus metrics, Grafana dashboard, Alertmanager rules, Evidently drift |

Guides: [architecture](docs/ARCHITECTURE.md) · [deployment](docs/DEPLOYMENT.md) · [monitoring](docs/MONITORING.md) ·
[10-minute demo](docs/DEMO.md) · [model card](docs/MODEL_CARD.md) (generated by `scripts/model_card.py`).

```powershell
dvc repro                                  # whole pipeline; only changed stages rerun
dvc metrics show                           # artifacts/eval/summary.json
python scripts/promote.py status           # champion / challenger of each model
```

The raw 45 GB dataset is **not** versioned. It stays on Kaggle; the pipeline versions the splits, the new
images and every derived artifact, which is enough to reproduce each model.

**No cross-validation.** Each of the 3 backbones takes hours of Kaggle GPU time per training run; K-fold would multiply that by K.
Instead, a patient-level validation set selects and calibrates, and the official NIH test list (25 596 images)
gives patient-bootstrap 95% confidence intervals.

## Key design choices
- **Patient-level splits.** NIH patients have up to hundreds of follow-up images. Splitting by image leaks patients into the test set.
- **No horizontal flips.** Flipping moves the heart to the wrong side and corrupts Cardiomegaly.
- **pos_weight per label.** Positive rates range from about 0.2% (Hernia) to about 18% (Infiltration).
- **Picklable transforms.** No lambdas, so `num_workers > 0` works on Windows.

## Datasets and licences
- NIH ChestX-ray14: NIH Clinical Center; cite Wang et al., CVPR 2017.
- CheXpert: Stanford AIMI, research-use agreement.
- MIMIC-CXR: PhysioNet credentialed access.
