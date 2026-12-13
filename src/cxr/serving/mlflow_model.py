"""The serving bundle as an MLflow pyfunc model, so it can live in the Model Registry.

A registered version contains everything the app needs: each member's checkpoint and
calibration, the ensemble calibration and test metrics (artifact "bundle", the same layout as
models/<mode>/), plus the cxr package (code_paths). Anyone can then run it with

    model = mlflow.pyfunc.load_model("models:/cxr-ensemble@champion")
    model.predict(pd.DataFrame({"image_path": ["00000001_000.png"]}))

which returns one row per image: calibrated probability and status (positive / uncertain / negative)
for every finding. The API itself downloads the bundle (scripts/fetch_serving_models.py) and uses
ServingPredictor directly, to also get Grad-CAM maps.
"""
from __future__ import annotations

import mlflow.pyfunc
import pandas as pd


class CXRServingModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        from cxr.serving.predictor import ServingPredictor
        self.predictor = ServingPredictor(context.artifacts["bundle"])

    def predict(self, context, model_input: pd.DataFrame, params=None) -> pd.DataFrame:
        rows = []
        for path in model_input["image_path"]:
            res = self.predictor.predict(path, explain="none")
            row = {}
            for f in res["findings"]:
                row[f["label"]] = f["probability"]
                row[f"{f['label']}__status"] = f["status"]
            rows.append(row)
        return pd.DataFrame(rows)


def signature(labels: list[str]):
    from mlflow.models import ModelSignature
    from mlflow.types import ColSpec, Schema
    outputs = [ColSpec("double", l) for l in labels] + [ColSpec("string", f"{l}__status") for l in labels]
    return ModelSignature(inputs=Schema([ColSpec("string", "image_path")]), outputs=Schema(outputs))
