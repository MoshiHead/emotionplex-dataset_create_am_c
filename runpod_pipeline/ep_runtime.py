"""Shared runtime helpers for the EmotionPlex RunPod pipeline.

Added to the cloned EmotionPlex repo (dataset/) by the RunPod notebooks.
Standard library only, so the notebook kernel and the worker venv can both
import it.

Contents: logging, atomic file writes, crash-tolerant JSONL checkpoints,
GPU inventory + worker planning, process helpers, and a progress/ETA tracker.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Iterable, Iterator

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"


def setup_logging(name: str, log_file: Path | str | None, *, level: int = logging.INFO,
                  console: bool = True) -> logging.Logger:
    """Logger writing to ``log_file`` (append) and optionally stdout."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.propagate = False
    for h in list(logger.handlers):
        logger.removeHandler(h)
        h.close()
    fmt = logging.Formatter(LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    if log_file is not None:
        Path(log_file).parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(str(log_file), mode="a", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
    if console:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def fmt_duration(seconds: float | None) -> str:
    if seconds is None or seconds != seconds or seconds == float("inf"):
        return "--:--:--"
    seconds = max(0, int(round(seconds)))
    d, rem = divmod(seconds, 86400)
    h, rem = divmod(rem, 3600)
    m, s = divmod(rem, 60)
    return f"{d}d {h:02d}:{m:02d}:{s:02d}" if d else f"{h:02d}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# Atomic writes
# ---------------------------------------------------------------------------


def _tmp_sibling(path: Path, suffix: str | None = None) -> Path:
    suffix = path.suffix if suffix is None else suffix
    return path.with_name(f".{path.stem}.tmp-{os.getpid()}-{time.monotonic_ns()}{suffix}")


def _replace(tmp: Path, path: Path) -> None:
    # POSIX rename is atomic even if a reader holds the target open. Windows
    # refuses while it is open, so retry briefly (only matters for local tests).
    for i in range(50):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if os.name != "nt" or i == 49:
                raise
            time.sleep(0.05)


def atomic_write_bytes(path: Path | str, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(path)
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    _replace(tmp, path)


def atomic_write_text(path: Path | str, text: str) -> None:
    atomic_write_bytes(path, text.encode("utf-8"))


def atomic_write_json(path: Path | str, obj, *, indent: int | None = 2,
                      trailing_newline: bool = True, ensure_ascii: bool = True) -> None:
    text = json.dumps(obj, indent=indent, ensure_ascii=ensure_ascii)
    if trailing_newline:
        text += "\n"
    atomic_write_text(path, text)


def atomic_write_wav(path: Path | str, data, sr: int, subtype: str | None = None) -> None:
    """soundfile write via temp file + rename (same dir, keeps .wav suffix)."""
    import soundfile as sf  # local import: kernel may not have soundfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_sibling(path, ".wav")
    try:
        sf.write(str(tmp), data, sr, subtype=subtype)
        with open(tmp, "rb+") as f:
            os.fsync(f.fileno())
        _replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink(missing_ok=True)


def cleanup_tmp_files(root: Path | str, max_depth_dirs: Iterable[str] | None = None) -> int:
    """Remove stray ``.<stem>.tmp-*`` files left by killed writers. Returns count."""
    root = Path(root)
    if not root.exists():
        return 0
    n = 0
    dirs = [root] if max_depth_dirs is None else [root / d for d in max_depth_dirs]
    for d in dirs:
        if not d.exists():
            continue
        for p in d.rglob(".*.tmp-*"):
            try:
                p.unlink()
                n += 1
            except OSError:
                pass
    return n


# ---------------------------------------------------------------------------
# JSONL helpers
# ---------------------------------------------------------------------------


def read_jsonl(path: Path | str, *, tolerant: bool = True) -> list[dict]:
    """Read JSONL. With ``tolerant``, skip a truncated/corrupt trailing line."""
    path = Path(path)
    if not path.exists():
        return []
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        lines = f.read().split("\n")
    for i, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if tolerant:
                continue
            raise ValueError(f"{path}:{i + 1}: invalid JSON")
    return rows


def write_jsonl(path: Path | str, rows: Iterable[dict], *, ensure_ascii: bool = True) -> None:
    text = "".join(json.dumps(r, ensure_ascii=ensure_ascii) + "\n" for r in rows)
    atomic_write_text(path, text)


class JsonlAppender:
    """Append-only, fsync'ed JSONL checkpoint owned by one process.

    On open, a partially written last line (crash mid-write) is truncated so
    later appends never get glued onto a broken record.
    """

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._repair_tail()
        self._f = self.path.open("a", encoding="utf-8")

    def _repair_tail(self) -> None:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return
        with self.path.open("rb+") as f:
            data = f.read()
            if data.endswith(b"\n"):
                return
            cut = data.rfind(b"\n") + 1  # 0 when no newline at all
            f.seek(cut)
            f.truncate()

    def append(self, row: dict) -> None:
        self._f.write(json.dumps(row, ensure_ascii=False) + "\n")
        self._f.flush()
        os.fsync(self._f.fileno())

    def close(self) -> None:
        try:
            self._f.close()
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Hashing / partitioning
# ---------------------------------------------------------------------------


def stable_bucket(key: str, n: int) -> int:
    return int(hashlib.md5(key.encode("utf-8")).hexdigest()[:8], 16) % max(int(n), 1)


def file_sha256(path: Path | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# File placement (hardlink / copy)
# ---------------------------------------------------------------------------


def place_file(src: Path | str, dst: Path | str, mode: str = "hardlink") -> str:
    """Put ``src`` at ``dst`` without ever writing into ``src``.

    mode: "hardlink" (falls back to copy across filesystems) or "copy".
    Existing identical-size ``dst`` is kept. Returns the action taken.
    """
    src, dst = Path(src), Path(dst)
    if dst.exists():
        if dst.stat().st_size == src.stat().st_size:
            return "exists"
        dst.unlink()
    dst.parent.mkdir(parents=True, exist_ok=True)
    if mode == "hardlink":
        try:
            os.link(src, dst)
            return "hardlink"
        except OSError:
            pass
    tmp = _tmp_sibling(dst)
    shutil.copy2(src, tmp)
    _replace(tmp, dst)
    return "copy"


# ---------------------------------------------------------------------------
# Processes
# ---------------------------------------------------------------------------


def pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    if os.name == "nt":  # local testing only; RunPod is Linux
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, int(pid))
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # Zombie check (child of a dead parent that nobody reaped).
    try:
        with open(f"/proc/{int(pid)}/stat") as f:
            if f.read().split()[2] == "Z":
                return False
    except OSError:
        pass
    return True


def pid_is(pid: int | None, needle: str) -> bool:
    """Alive and its command line contains ``needle`` (guards against PID reuse
    after a pod restart). Falls back to pid_alive where /proc is unavailable."""
    if not pid_alive(pid):
        return False
    try:
        with open(f"/proc/{int(pid)}/cmdline", "rb") as f:
            return needle.encode() in f.read()
    except OSError:
        return True


def read_pidfile(path: Path | str) -> int | None:
    try:
        return int(Path(path).read_text().strip().split()[0])
    except (OSError, ValueError, IndexError):
        return None


# ---------------------------------------------------------------------------
# GPUs
# ---------------------------------------------------------------------------


def gpu_inventory() -> list[dict]:
    """GPUs visible to this container via nvidia-smi (no torch import)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return []
    q = "index,name,memory.total,memory.used,memory.free,compute_cap,uuid"
    try:
        out = subprocess.run(
            [exe, f"--query-gpu={q}", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=60, check=True,
        ).stdout
    except Exception:
        # Older drivers lack compute_cap.
        try:
            out = subprocess.run(
                [exe, "--query-gpu=index,name,memory.total,memory.used,memory.free,uuid",
                 "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=60, check=True,
            ).stdout
            out = "\n".join(
                ",".join(r.split(",")[:5] + [" ?"] + r.split(",")[5:])
                for r in out.strip().splitlines()
            )
        except Exception:
            return []
    gpus = []
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    allowed = None
    if visible not in (None, ""):
        allowed = {v.strip() for v in visible.split(",")}
    for line in out.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 7:
            continue
        idx, name, tot, used, free, cc, uuid = parts[:7]
        if allowed is not None and idx not in allowed and uuid not in allowed:
            continue
        gpus.append({
            "index": int(idx),
            "name": name,
            "memory_total_mb": int(float(tot)),
            "memory_used_mb": int(float(used)),
            "memory_free_mb": int(float(free)),
            "compute_cap": cc,
            "uuid": uuid,
        })
    return gpus


def plan_workers(
    gpus: list[dict],
    *,
    per_worker_gb: float,
    reserve_gb: float = 2.0,
    max_per_gpu: int = 4,
    min_free_gb: float | None = None,
    cpu_count: int | None = None,
    cpu_threads_per_worker: int = 2,
    override_per_gpu: int | None = None,
) -> list[dict]:
    """Assign worker processes to GPUs by free memory and CPU budget.

    Returns ``[{"worker_id", "gpu", "gpu_name", "threads"}]``; one CPU worker
    when no GPU is present.
    """
    cpu_count = cpu_count or os.cpu_count() or 4
    plan: list[dict] = []
    if not gpus:
        return [{"worker_id": 0, "gpu": None, "gpu_name": "cpu", "threads": max(1, cpu_count)}]
    min_free = per_worker_gb if min_free_gb is None else min_free_gb
    for g in gpus:
        free_gb = g["memory_free_mb"] / 1024.0
        if override_per_gpu:
            k = int(override_per_gpu)
        else:
            if free_gb < min_free:
                continue
            k = int((free_gb - reserve_gb) // per_worker_gb)
            k = max(1, min(k, max_per_gpu))
        for _ in range(k):
            plan.append({"gpu": g["index"], "gpu_name": g["name"]})
    if not plan:
        raise RuntimeError(
            "No GPU has enough free memory for a worker "
            f"(need ~{per_worker_gb:.1f} GB free). GPUs: "
            + ", ".join(f"{g['index']}:{g['name']} free={g['memory_free_mb']}MB" for g in gpus)
        )
    # CPU budget: keep >= cpu_threads_per_worker threads per worker.
    max_workers_cpu = max(1, (cpu_count - 1) // max(1, cpu_threads_per_worker))
    if len(plan) > max_workers_cpu and not override_per_gpu:
        # Drop round-robin from the most loaded GPUs.
        plan.sort(key=lambda w: w["gpu"])
        while len(plan) > max_workers_cpu:
            counts: dict[int, int] = {}
            for w in plan:
                counts[w["gpu"]] = counts.get(w["gpu"], 0) + 1
            busiest = max(counts, key=lambda k: counts[k])
            for i in range(len(plan) - 1, -1, -1):
                if plan[i]["gpu"] == busiest:
                    plan.pop(i)
                    break
    threads = max(1, (cpu_count - 1) // len(plan))
    # Interleave GPUs so worker ids spread across devices.
    by_gpu: dict[int, list[dict]] = {}
    for w in plan:
        by_gpu.setdefault(w["gpu"], []).append(w)
    ordered: list[dict] = []
    while any(by_gpu.values()):
        for gid in sorted(by_gpu):
            if by_gpu[gid]:
                ordered.append(by_gpu[gid].pop(0))
    for i, w in enumerate(ordered):
        w["worker_id"] = i
        w["threads"] = threads
    return ordered


# ---------------------------------------------------------------------------
# Progress
# ---------------------------------------------------------------------------


class Progress:
    """Total/completed/failed/remaining with rate + ETA; persisted atomically."""

    def __init__(self, stage: str, total: int, already_done: int, path: Path | str | None):
        self.stage = stage
        self.total = int(total)
        self.already_done = int(already_done)
        self.session_done = 0
        self.failed = 0
        self.t0 = time.time()
        self.path = Path(path) if path else None
        self.extra: dict = {}

    @property
    def completed(self) -> int:
        return min(self.total, self.already_done + self.session_done)

    @property
    def remaining(self) -> int:
        return max(0, self.total - self.completed)

    def snapshot(self) -> dict:
        elapsed = time.time() - self.t0
        rate = self.session_done / elapsed if elapsed > 0 and self.session_done else 0.0
        eta = self.remaining / rate if rate > 0 else None
        return {
            "stage": self.stage,
            "total": self.total,
            "completed": self.completed,
            "completed_this_session": self.session_done,
            "failed": self.failed,
            "remaining": self.remaining,
            "percent": round(100.0 * self.completed / self.total, 2) if self.total else 100.0,
            "elapsed_sec": round(elapsed, 1),
            "elapsed": fmt_duration(elapsed),
            "rate_per_hour": round(rate * 3600.0, 1),
            "eta_sec": round(eta, 1) if eta is not None else None,
            "eta": fmt_duration(eta),
            "updated_at": now_iso(),
            **self.extra,
        }

    def save(self) -> dict:
        snap = self.snapshot()
        if self.path is not None:
            atomic_write_json(self.path, snap)
        return snap

    def line(self) -> str:
        s = self.snapshot()
        return (
            f"[{s['stage']}] {s['completed']}/{s['total']} ({s['percent']:.1f}%) "
            f"failed={s['failed']} remaining={s['remaining']} "
            f"elapsed={s['elapsed']} rate={s['rate_per_hour']:.0f}/h eta={s['eta']}"
        )


def iter_chunks(seq: list, n: int) -> Iterator[list]:
    for i in range(0, len(seq), n):
        yield seq[i:i + n]
