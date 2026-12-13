"""Register the MedVision flows as Prefect deployments and run them (keep this process running).

    docker compose -f deploy/platform/docker-compose.yml up -d prefect
    $env:PREFECT_API_URL="http://localhost:4200/api"     # (bash: export PREFECT_API_URL=...)
    python flows/serve.py

Deployments (Prefect UI, http://localhost:4200 -> Deployments):
  ingest-new-data/hourly            every hour
  drift-watch/daily                 every day at 06:00
  model-health/every-15-min         every 15 minutes
  continuous-training/ct-local      on demand: ingestion, drift, the API's alert webhook, or "Run" in the UI
  continuous-training/ct-kaggle     every Sunday 01:00 (full retrain on a Kaggle GPU)
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from medvision_flows import continuous_training, drift_watch, ingest_new_data, model_health  # noqa: E402
from prefect import serve  # noqa: E402

if __name__ == "__main__":
    serve(
        ingest_new_data.to_deployment(name="hourly", cron="0 * * * *", tags=["data"]),
        drift_watch.to_deployment(name="daily", cron="0 6 * * *", tags=["monitoring"]),
        model_health.to_deployment(name="every-15-min", interval=900, tags=["monitoring"]),
        continuous_training.to_deployment(name="ct-local", tags=["training"],
                                          parameters={"target": "local", "epochs": 2, "subset": 6000}),
        continuous_training.to_deployment(name="ct-kaggle", cron="0 1 * * 0", tags=["training"],
                                          parameters={"target": "kaggle", "trigger": "weekly schedule"}),
    )
