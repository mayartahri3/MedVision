#!/bin/sh
# Container start: fetch the served models from the MLflow Model Registry by alias, then serve.
# prod: MODEL_ALIAS=champion; staging: MODEL_ALIAS=challenger (falls back to champion).
set -e
if [ "${CXR_FETCH_MODELS:-1}" = "1" ]; then
  python scripts/fetch_serving_models.py --alias "${MODEL_ALIAS:-champion}" --fallback-alias "${MODEL_FALLBACK_ALIAS:-champion}"
fi
exec uvicorn api.main:app --host 0.0.0.0 --port 8000 --workers 1
