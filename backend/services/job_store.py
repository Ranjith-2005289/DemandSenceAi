"""
In-memory job tracker for forecast runs.

A forecast runs in a background thread; the pipeline writes its real progress
here (stage transitions and per-model completion) and the frontend polls
GET /forecast/status/{job_id}. Finished jobs are kept for a short history so a
slow poll still sees the result.
"""
import threading
import time
import uuid
from collections import OrderedDict

_lock = threading.Lock()
_jobs: "OrderedDict[str, dict]" = OrderedDict()
_MAX_JOBS = 50

STAGES = ("preprocessing", "training", "selection", "forecast")


def create_job() -> str:
    job_id = uuid.uuid4().hex
    with _lock:
        _jobs[job_id] = {
            "job_id": job_id,
            "state": "running",          # running | success | error
            "stages": {s: "pending" for s in STAGES},
            "models": {},                # name -> pending | running | success | failed | timeout
            "error": None,
            "result": None,
            "started_at": time.time(),
            "updated_at": time.time(),
        }
        while len(_jobs) > _MAX_JOBS:
            _jobs.popitem(last=False)
    return job_id


def _touch(job: dict) -> None:
    job["updated_at"] = time.time()


def set_stage(job_id: str | None, stage: str, status: str) -> None:
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if job and stage in job["stages"]:
            job["stages"][stage] = status
            _touch(job)


def set_models(job_id: str | None, names: list[str]) -> None:
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if job:
            job["models"] = {n: "running" for n in names}
            _touch(job)


def set_model(job_id: str | None, name: str, status: str) -> None:
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if job:
            job["models"][name] = status
            _touch(job)


def succeed(job_id: str | None, result: dict) -> None:
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if job:
            job["state"] = "success"
            job["stages"] = {s: "done" for s in STAGES}
            job["result"] = result
            _touch(job)


def fail(job_id: str | None, error: str) -> None:
    if not job_id:
        return
    with _lock:
        job = _jobs.get(job_id)
        if job:
            job["state"] = "error"
            job["error"] = error
            for s, st in job["stages"].items():
                if st == "running":
                    job["stages"][s] = "failed"
            _touch(job)


def get(job_id: str) -> dict | None:
    with _lock:
        job = _jobs.get(job_id)
        if job is None:
            return None
        return {
            **job,
            "stages": dict(job["stages"]),
            "models": dict(job["models"]),
        }


class JobProgress:
    """Adapter passed into run_all_models so per-model progress reaches the job."""

    def __init__(self, job_id: str | None):
        self.job_id = job_id

    def start(self, names: list[str]) -> None:
        set_models(self.job_id, names)

    def model_done(self, name: str, status: str) -> None:
        set_model(self.job_id, name, status)
