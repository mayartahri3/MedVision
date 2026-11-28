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
| 3. Generative AI | 7 Report generation · 8 RAG assistant | ✅ code ready |
| 4. Application | 9 FastAPI + dashboard · 10 Docker, CI, docs | ⏳ |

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
tests/                     pytest unit tests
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

## Data versioning (DVC) and tracking (MLflow)
```bash
dvc init
dvc add data/processed/splits.csv data/processed/pos_weight.csv
git add data/processed/*.dvc .gitignore && git commit -m "Track patient-level splits"
# optional remote, e.g. DagsHub:  dvc remote add -d origin https://dagshub.com/<user>/cxr-assistant.dvc
```
The raw 45 GB dataset is **not** versioned. It stays on Kaggle, and only the split definition is tracked,
which is enough to reproduce every experiment.

## Key design choices
- **Patient-level splits.** NIH patients have up to hundreds of follow-up images. Splitting by image leaks patients into the test set.
- **No horizontal flips.** Flipping moves the heart to the wrong side and corrupts Cardiomegaly.
- **pos_weight per label.** Positive rates range from about 0.2% (Hernia) to about 18% (Infiltration).
- **Picklable transforms.** No lambdas, so `num_workers > 0` works on Windows.

## Datasets and licences
- NIH ChestX-ray14: NIH Clinical Center; cite Wang et al., CVPR 2017.
- CheXpert: Stanford AIMI, research-use agreement.
- MIMIC-CXR: PhysioNet credentialed access.
