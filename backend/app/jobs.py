"""Asynchronous job queue.

Two worker threads:

* ``gpu`` - every inference job (generate, img2img, upscale, enhance). Jobs run
  strictly one at a time, so two pipelines never compete for VRAM and a failing
  job cannot corrupt another one's state. After each job the CUDA cache is freed.
* ``io`` - model downloads and imports, so a multi-GB download never blocks
  image work.

Jobs report progress through a ``JobContext`` and are cancelled cooperatively:
long loops (diffusion steps, upscaling tiles) call ``ctx.check()``, which raises
``JobCancelled`` once cancellation was requested.
"""

from __future__ import annotations

import logging
import queue
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from .db import Database

log = logging.getLogger("studio.jobs")

ACTIVE = ("queued", "running")


class JobCancelled(Exception):
    pass


class UserFacingError(Exception):
    """An error whose message is safe and meaningful to show in the UI."""


@dataclass
class Job:
    id: str
    type: str
    params: dict[str, Any]
    queue: str
    status: str = "queued"
    progress: float = 0.0
    message: str = "Waiting in queue"
    stage: str | None = None
    preview: str | None = None  # data URL of an in-progress preview
    result: dict[str, Any] | None = None
    error: str | None = None
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)
    fn: Callable[["JobContext"], dict[str, Any]] | None = field(default=None, repr=False)

    def public(self, include_preview: bool = True) -> dict[str, Any]:
        eta = None
        if self.status == "running" and self.started_at and self.progress > 0.02:
            elapsed = time.time() - self.started_at
            eta = max(0.0, elapsed / self.progress - elapsed)
        return {
            "id": self.id,
            "type": self.type,
            "status": self.status,
            "progress": round(self.progress, 4),
            "message": self.message,
            "stage": self.stage,
            "preview": self.preview if include_preview else None,
            "result": self.result,
            "error": self.error,
            "params": self.params,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "eta_seconds": round(eta, 1) if eta is not None else None,
        }

    def record(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "type": self.type,
            "status": self.status,
            "params": self.params,
            "result": self.result,
            "error": self.error,
            "created_at": self.created_at,
            "started_at": self.started_at,
            "finished_at": self.finished_at,
        }


class JobContext:
    def __init__(self, job: Job, thermal_limit: int = 0):
        self.job = job
        self.thermal_limit = thermal_limit
        self._last_thermal = 0.0

    @property
    def id(self) -> str:
        return self.job.id

    def check(self) -> None:
        if self.job.cancel_event.is_set():
            raise JobCancelled()

    @property
    def cancelled(self) -> bool:
        return self.job.cancel_event.is_set()

    def progress(
        self,
        fraction: float | None = None,
        message: str | None = None,
        *,
        stage: str | None = None,
        preview: str | None = None,
    ) -> None:
        if fraction is not None:
            self.job.progress = float(min(1.0, max(0.0, fraction)))
        if message is not None:
            self.job.message = message
        if stage is not None:
            self.job.stage = stage
        if preview is not None:
            self.job.preview = preview
        self.check()
        if self.thermal_limit and time.time() - self._last_thermal > 2:
            from .hardware import thermal_wait

            self._last_thermal = time.time()
            msg = self.job.message

            def report(text: str) -> None:
                self.job.message = text

            thermal_wait(self.thermal_limit, report, self.check)
            self.job.message = msg


class JobManager:
    MAX_KEPT = 300

    def __init__(
        self,
        db: Database,
        on_job_end: Callable[[Job], None] | None = None,
        thermal_limit: Callable[[], int] | None = None,
    ):
        self.db = db
        self._thermal_limit = thermal_limit
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queues: dict[str, queue.Queue[str | None]] = {"gpu": queue.Queue(), "io": queue.Queue()}
        self._current: dict[str, str | None] = {"gpu": None, "io": None}
        self._threads: list[threading.Thread] = []
        self._on_job_end = on_job_end
        self._stopping = False

    def start(self) -> None:
        n = self.db.mark_interrupted_jobs()
        if n:
            log.warning("Marked %d unfinished job(s) from a previous run as interrupted", n)
        for name in self._queues:
            t = threading.Thread(target=self._worker, args=(name,), name=f"job-worker-{name}", daemon=True)
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stopping = True
        with self._lock:
            for j in self._jobs.values():
                if j.status in ACTIVE:
                    j.cancel_event.set()
        for q in self._queues.values():
            q.put(None)
        for t in self._threads:
            t.join(timeout=10)

    # ---- public API ------------------------------------------------------------
    def submit(
        self, job_type: str, params: dict[str, Any], fn: Callable[[JobContext], dict[str, Any]], queue_name: str = "gpu"
    ) -> Job:
        job = Job(id=uuid.uuid4().hex, type=job_type, params=params, queue=queue_name, fn=fn)
        with self._lock:
            self._jobs[job.id] = job
            self._trim()
        self.db.upsert_job(job.record())
        self._queues[queue_name].put(job.id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def get_public(self, job_id: str) -> dict[str, Any] | None:
        job = self.get(job_id)
        if job:
            d = job.public()
            if job.status == "queued":
                d["queue_position"] = self.queue_position(job)
            return d
        rec = self.db.get_job(job_id)
        if rec:
            rec.update(progress=1.0 if rec["status"] == "completed" else 0.0, message=rec["status"], preview=None)
        return rec

    def list(self, active_only: bool = False, limit: int = 50) -> list[dict[str, Any]]:
        with self._lock:
            jobs = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
        if active_only:
            jobs = [j for j in jobs if j.status in ACTIVE]
        return [j.public(include_preview=False) for j in jobs[:limit]]

    def queue_position(self, job: Job) -> int:
        with self._lock:
            waiting = sorted(
                (j for j in self._jobs.values() if j.queue == job.queue and j.status == "queued"),
                key=lambda j: j.created_at,
            )
        return next((i + 1 for i, j in enumerate(waiting) if j.id == job.id), 0)

    def cancel(self, job_id: str) -> Job | None:
        job = self.get(job_id)
        if not job:
            return None
        if job.status in ACTIVE:
            job.cancel_event.set()
            if job.status == "queued":
                self._finish(job, "cancelled", message="Cancelled before it started")
            else:
                job.message = "Cancelling..."
        return job

    def current(self, queue_name: str = "gpu") -> dict[str, Any] | None:
        jid = self._current.get(queue_name)
        job = self.get(jid) if jid else None
        return job.public(include_preview=False) if job else None

    # ---- internals ---------------------------------------------------------------
    def _trim(self) -> None:
        if len(self._jobs) <= self.MAX_KEPT:
            return
        done = sorted((j for j in self._jobs.values() if j.status not in ACTIVE), key=lambda j: j.created_at)
        for j in done[: len(self._jobs) - self.MAX_KEPT]:
            del self._jobs[j.id]

    def _finish(self, job: Job, status: str, *, message: str, error: str | None = None) -> None:
        job.status = status
        job.message = message
        job.error = error
        job.finished_at = time.time()
        job.preview = None if status == "completed" else job.preview
        if status == "completed":
            job.progress = 1.0
        self.db.upsert_job(job.record())

    def _worker(self, queue_name: str) -> None:
        q = self._queues[queue_name]
        while not self._stopping:
            job_id = q.get()
            if job_id is None:
                break
            job = self.get(job_id)
            if not job or job.status != "queued":
                continue
            self._current[queue_name] = job.id
            job.status = "running"
            job.started_at = time.time()
            job.message = "Starting"
            self.db.upsert_job(job.record())
            limit = self._thermal_limit() if (self._thermal_limit and queue_name == "gpu") else 0
            ctx = JobContext(job, thermal_limit=limit)
            try:
                ctx.check()
                assert job.fn is not None
                job.result = job.fn(ctx)
                self._finish(job, "completed", message="Done")
            except JobCancelled:
                self._finish(job, "cancelled", message="Cancelled")
            except UserFacingError as e:
                log.warning("Job %s (%s) failed: %s", job.id, job.type, e)
                self._finish(job, "failed", message="Failed", error=str(e))
            except Exception as e:  # noqa: BLE001 - a job must never kill the worker
                log.error("Job %s (%s) crashed:\n%s", job.id, job.type, traceback.format_exc())
                self._finish(job, "failed", message="Failed", error=describe_exception(e))
            finally:
                job.fn = None
                self._current[queue_name] = None
                if self._on_job_end:
                    try:
                        self._on_job_end(job)
                    except Exception:  # noqa: BLE001
                        log.exception("on_job_end hook failed")


def describe_exception(e: BaseException) -> str:
    """Turn low-level failures into messages a user can act on."""
    text = str(e) or e.__class__.__name__
    low = text.lower()
    if "out of memory" in low or e.__class__.__name__ == "OutOfMemoryError":
        return (
            "The GPU ran out of memory even after automatic retries. Try a smaller resolution, "
            "a smaller tile size, enable CPU offloading in Settings, or close other GPU applications."
        )
    if "no kernel image is available" in low or "cuda capability" in low:
        return (
            "This PyTorch build does not support your GPU architecture. Reinstall PyTorch for your GPU "
            "(see README: 'GPU compatibility'), or switch the device to CPU in Settings."
        )
    if "cuda error" in low or "cudnn" in low:
        return f"CUDA error: {text}. Restarting the application usually clears this."
    return f"{e.__class__.__name__}: {text}"
