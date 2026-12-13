"""CXR Assistant API (FastAPI).

Run:   uvicorn api.main:app --port 8000          (docs at http://localhost:8000/docs)
The React build (frontend/dist) is served at "/" when present, so one process runs everything.
"""
from __future__ import annotations

import csv
import io
import sys
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))
from api import observability as obs  # noqa: E402
from api.service import Services  # noqa: E402

services: Services | None = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    global services
    services = Services()
    yield
    services.executor.shutdown(wait=False, cancel_futures=True)
    services.monitor.stop()


app = FastAPI(title="CXR Assistant API", version="1.0",
              description="AI decision support for chest X-ray reading - research prototype, not a medical device.",
              lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def http_metrics(request: Request, call_next):
    import time
    t0 = time.perf_counter()
    status = 500
    try:
        response = await call_next(request)
        status = response.status_code
        return response
    finally:
        route = request.scope.get("route")
        path = getattr(route, "path", None) or ("/static" if request.url.path.startswith("/assets") else "other")
        if path != "/metrics":
            obs.HTTP_REQUESTS.labels(method=request.method, route=path, status=str(status)).inc()
            obs.HTTP_LATENCY.labels(route=path).observe(time.perf_counter() - t0)


def svc() -> Services:
    if services is None:
        raise HTTPException(503, "service starting")
    return services


def _case_or_404(case_id: str) -> dict:
    c = svc().get_case(case_id)
    if c is None:
        raise HTTPException(404, "case not found")
    return c


class AskIn(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class ReviewIn(BaseModel):
    decision: Literal["approved", "edited", "rejected"]
    final_report: str | None = None
    comment: str | None = Field(default=None, max_length=2000)
    reviewer: str | None = Field(default=None, max_length=100)


@app.get("/health")
def health():
    return {"status": "ok", "modes": svc().modes}


@app.get("/api/models")
def models():
    return svc().info()


@app.post("/api/cases")
def create_case(file: UploadFile = File(...), mode: str | None = Form(None)):
    """Upload a chest X-ray (PNG/JPG/DICOM): prediction + Grad-CAM now, report generated in the background."""
    try:
        return svc().create_case(file.filename or "upload.png", file.file.read(), mode)
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@app.get("/api/cases")
def list_cases(limit: int = 100):
    return svc().db.list_cases(limit)


@app.get("/api/cases/{case_id}")
def get_case(case_id: str):
    return _case_or_404(case_id)


@app.get("/api/cases/{case_id}/image")
def case_image(case_id: str):
    _case_or_404(case_id)
    return FileResponse(svc().cases_dir / case_id / "image.png", media_type="image/png")


@app.get("/api/cases/{case_id}/heatmaps/{label}")
def case_heatmap(case_id: str, label: str):
    c = _case_or_404(case_id)
    if label not in (c["heatmaps"] or []):
        raise HTTPException(404, "no heatmap for this finding")
    return FileResponse(svc().cases_dir / case_id / f"heatmap_{label}.png", media_type="image/png")


@app.post("/api/cases/{case_id}/report")
def regenerate_report(case_id: str):
    _case_or_404(case_id)
    svc().queue_report(case_id)
    return {"report_status": "pending"}


@app.post("/api/cases/{case_id}/ask")
def ask(case_id: str, body: AskIn):
    _case_or_404(case_id)
    try:
        return svc().ask(case_id, body.question)
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.post("/api/ask")
def ask_general(body: AskIn):
    try:
        return svc().ask(None, body.question)
    except RuntimeError as e:
        raise HTTPException(503, str(e)) from e


@app.post("/api/cases/{case_id}/review")
def review(case_id: str, body: ReviewIn):
    c = _case_or_404(case_id)
    if c["report_status"] != "ready" and body.decision != "rejected":
        raise HTTPException(409, "the report is not ready yet")
    if body.decision == "edited" and not (body.final_report or "").strip():
        raise HTTPException(422, "an edited review needs the final report text")
    return svc().review(case_id, body.decision, body.final_report, body.comment, body.reviewer)


@app.get("/api/stats")
def stats():
    return svc().db.stats()


@app.get("/api/monitoring")
def monitoring():
    """Latency, flag rates vs test set (drift), report generation, reviews, RAG; plus the MLflow run."""
    return svc().monitoring()


@app.get("/metrics", include_in_schema=False)
def metrics():
    """Prometheus scrape endpoint."""
    return Response(obs.metrics_payload(services.drift if services else None), media_type="text/plain; version=0.0.4")


@app.post("/api/alerts")
def alerts_webhook(payload: dict):
    """Alertmanager webhook: records alerts; a firing alert labelled action=retrain starts continuous training."""
    return svc().handle_alerts(payload)


@app.get("/api/alerts")
def recent_alerts():
    return svc().alerts


@app.get("/api/feedback.csv")
def feedback_csv():
    rows = svc().db.export_reviews()
    buf = io.StringIO()
    if rows:
        w = csv.DictWriter(buf, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    return StreamingResponse(iter([buf.getvalue()]), media_type="text/csv",
                             headers={"Content-Disposition": "attachment; filename=radiologist_feedback.csv"})


# ---- React single-page app (production build) ------------------------------------------
DIST = ROOT / "frontend" / "dist"
if DIST.exists():
    app.mount("/assets", StaticFiles(directory=DIST / "assets"), name="assets")

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa(full_path: str):
        f = DIST / full_path
        return FileResponse(f if full_path and f.is_file() else DIST / "index.html")
