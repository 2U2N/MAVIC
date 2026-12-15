"""Per-video processing with atomic checkpoints, optionally across worker processes."""
import hashlib
import json
import math
import multiprocessing
import os
import subprocess
import tempfile
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, ThreadPoolExecutor, wait
from pathlib import Path

import pandas as pd

STAGES = ("appearance", "motion", "acoustic", "language", "transcription", "text")
PARENT = {"transcription": "language", "text": "transcription"}
VERSION = "mavic-extract-1.0.1"
DURATION_SOURCES = ("file", "metadata")
HASH_THREADS = 8
WORKER_TASKS = 25  # replace each worker process after this many videos to bound memory

def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as f:
        json.dump(data, f, allow_nan=False, ensure_ascii=False)
        temp = f.name
    os.replace(temp, path)

def number(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None

def probe(path):
    args = ["ffprobe","-v","error","-show_streams","-show_format","-of","json",str(path)]
    media = json.loads(subprocess.check_output(args, stderr=subprocess.PIPE))
    stream = next((s for s in media["streams"] if s["codec_type"] == "video"), None)
    if stream is None:
        raise ValueError("Missing video stream")
    duration = number(stream.get("duration")) or number(media["format"].get("duration"))
    if duration is None or duration <= 0:
        raise ValueError("Missing positive video duration")
    subprocess.run(["ffmpeg","-loglevel","error","-xerror","-i",str(path),"-an","-frames:v","1","-f","null","-"], check=True, capture_output=True)
    return duration, any(s["codec_type"] == "audio" for s in media["streams"])

def reported_duration(path):
    """Duration reported by the platform in a yt-dlp sidecar <stem>.info.json, if any."""
    sidecar = Path(path).with_suffix(".info.json")
    if not sidecar.is_file():
        return None
    value = number(json.loads(sidecar.read_text(encoding="utf8")).get("duration"))
    return value if value is not None and value > 0 else None

def signed(item):
    item["signature"] = hashlib.sha256(json.dumps(item, sort_keys=True).encode()).hexdigest()
    return item

_WORKER = None

def _worker_init(folder):
    global _WORKER
    import cv2
    cv2.setNumThreads(1)
    _WORKER = Project(folder)

def _worker_process(*job):
    return _WORKER._process(*job)

class Project:
    def __init__(self, folder):
        self.folder = Path(folder).resolve()
        self.manifest = json.loads((self.folder / "manifest.json").read_text())

    @classmethod
    def inspect(cls, videos, results, *, duration_source="file"):
        """Index a video folder.

        duration_source chooses the value exported as duration_seconds: "file" uses the
        measured container duration; "metadata" uses the platform-reported duration in a
        yt-dlp <stem>.info.json sidecar, as in the MAVIC study. Processing always uses the
        measured duration.
        """
        if duration_source not in DURATION_SOURCES:
            raise ValueError(f"duration_source must be one of {DURATION_SOURCES}")
        videos, results = Path(videos).resolve(), Path(results).resolve()
        if not videos.is_dir():
            raise ValueError(f"Video folder does not exist: {videos}")
        paths, ids = [], set()
        for path in sorted(videos.iterdir()):
            if not path.is_file() or path.suffix.lower() not in {".mp4",".mkv",".mov",".webm",".avi"}:
                continue
            if path.stem in ids:
                raise ValueError(f"Duplicate video ID: {path.stem}")
            ids.add(path.stem)
            paths.append(path)
        if not paths:
            raise ValueError(f"No supported videos found in {videos}")
        def index(path):
            row = dict(video_id=path.stem, path=str(path), sha256=digest(path), duration_seconds=None,
                       duration_source=duration_source, reported_duration_seconds=reported_duration(path), error="")
            try:
                row["duration_seconds"], row["has_audio"] = probe(path)
            except (ValueError, subprocess.CalledProcessError) as e:
                row["error"] = str(e)
            return row
        with ThreadPoolExecutor(HASH_THREADS) as pool:
            rows = list(pool.map(index, paths))
        atomic(results / "manifest.json", rows)
        return cls(results)

    @staticmethod
    def feature_duration(row):
        """The duration exported as duration_seconds and used for words per minute."""
        if row.get("duration_source", "file") == "metadata":
            return row.get("reported_duration_seconds")
        return row["duration_seconds"]

    def _file(self, row, stage):
        key = hashlib.sha256(row["video_id"].encode()).hexdigest()
        return self.folder / "records" / key / (stage + ".json")

    def record(self, row, stage):
        file = self._file(row, stage)
        if not file.exists():
            return {}
        item = json.loads(file.read_text())
        if item["input"] != row["sha256"] or item["version"] != VERSION:
            return {}
        if stage in PARENT:
            parent = self.record(row, PARENT[stage])
            if not parent or item["parent"] != parent["signature"]:
                return {}
        return item

    def verify_inputs(self):
        def changed(row):
            path = Path(row["path"])
            return not path.is_file() or digest(path) != row["sha256"]
        with ThreadPoolExecutor(HASH_THREADS) as pool:
            for row, bad in zip(self.manifest, pool.map(changed, self.manifest)):
                if bad:
                    raise ValueError(f"{Path(row['path']).name} changed. Rerun notebook 00 to refresh the manifest.")

    def run(self, stage, *, device="cpu", models=(), workers=1):
        """Run one stage for every video. workers > 1 processes videos in parallel processes."""
        self.verify_inputs()
        if stage not in STAGES:
            raise ValueError(f"Unknown stage {stage}")
        options = dict(device=device) if stage in ("language","transcription") else {}
        if stage == "text":
            options["models"] = sorted(models)
        jobs = [(row, stage, options, device, tuple(models)) for row in self.manifest]
        if workers <= 1:
            summary = [self._process(*job) for job in jobs]
        else:
            # Cached videos are summarised here; only pending ones go to workers.
            summary = {}
            pending = []
            for job in jobs:
                if self._current(job[0], stage, options):
                    summary[job[0]["video_id"]] = self._process(*job)
                else:
                    pending.append(job)
            for result in self._parallel(pending, workers):
                summary[result["video_id"]] = result
            summary = [summary[row["video_id"]] for row in self.manifest]
        return pd.DataFrame(summary)

    def _parallel(self, jobs, workers):
        """Run jobs in `workers` slots, each a one-process pool replaced after WORKER_TASKS videos.

        Replacing the process bounds the memory native libraries accumulate. Slots refill as soon
        as a video finishes, so one long video never idles the others. (max_tasks_per_child is not
        used: on Python 3.11 it can leave the executor without workers.)
        """
        context = multiprocessing.get_context("spawn")
        queue = iter(jobs)
        slots = {}
        def fill(pool=None, used=0):
            job = next(queue, None)
            if job is None or used >= WORKER_TASKS:
                if pool is not None:
                    pool.shutdown()
                pool, used = None, 0
            if job is None:
                return
            if pool is None:
                pool = ProcessPoolExecutor(1, mp_context=context, initializer=_worker_init, initargs=(str(self.folder),))
            slots[pool.submit(_worker_process, *job)] = (pool, used + 1)
        try:
            for _ in range(workers):
                fill()
            while slots:
                done, _ = wait(slots, return_when=FIRST_COMPLETED)
                for future in done:
                    pool, used = slots.pop(future)
                    yield future.result()
                    fill(pool, used)
        finally:
            for pool, _ in slots.values():
                pool.shutdown(wait=False, cancel_futures=True)

    def _current(self, row, stage, options):
        old = self.record(row, stage)
        return bool(old.get("ok") and not old["detail"].get("errors") and (old["options"] == options or old["detail"].get("imported")))

    def _process(self, row, stage, options, device, models):
        parent = self.record(row, PARENT[stage]) if stage in PARENT else {}
        file = self._file(row, stage)
        old = self.record(row, stage)
        state = "cached"
        current = self._current(row, stage, options)
        if not current:
            item = dict(version=VERSION, input=row["sha256"], parent=parent.get("signature"), options=options, values={}, detail={}, ok=False)
            try:
                if row["error"]:
                    raise ValueError(row["error"])
                if stage in PARENT and not parent.get("ok"):
                    raise ValueError(f"Complete the {PARENT[stage]} stage first")
                file.parent.mkdir(parents=True, exist_ok=True)
                values, detail = self._compute(stage, row, file, device, models, parent)
                item.update(ok=True, values={k:number(v) for k,v in values.items()}, detail=detail)
                state = "partial" if detail.get("errors") else ("skipped" if detail.get("reason") else "completed")
            except Exception as e:
                item["detail"] = {"reason":str(e)}
                state = "failed"
            atomic(file, signed(item))
            old = item
        return {"video_id":row["video_id"],"status":state,"reason":old["detail"].get("reason") or "; ".join(old["detail"].get("errors",{}).values())}

    def _compute(self, stage, row, file, device, models, parent):
        path = Path(row["path"])
        duration = row["duration_seconds"]
        if stage in ("acoustic","language") and row.get("has_audio") is False:
            return {}, {"reason":"No audio stream", "eligible":False}
        if stage == "appearance":
            from .appearance import measure
            return measure(path, duration, file.with_name("preview.png"))
        if stage == "acoustic":
            from .acoustic import measure
            return measure(path)
        if stage == "motion":
            from .motion import process_video
            return process_video(path)
        if stage == "language":
            from .speech import screen
            return screen(path, device)
        if stage == "transcription":
            from .speech import transcribe
            return transcribe(path, device, parent)
        from .linguistic import measure
        return measure(parent, self.feature_duration(row), models)
