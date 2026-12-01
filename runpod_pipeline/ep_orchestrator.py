#!/usr/bin/env python3
"""Multi-GPU orchestrator for one EmotionPlex pipeline stage.

  python ep_orchestrator.py --run-dir RUN --stage text|tts|align

* Finds every GPU visible to the container (nvidia-smi) and plans worker
  processes per GPU from free memory (--per-worker-gb), the CPU count, and
  --max-workers-per-gpu. Each worker is pinned to one GPU with
  CUDA_VISIBLE_DEVICES and gets an even share of CPU threads.
* Writes live progress (total / completed / failed / remaining / elapsed /
  rate / ETA) to RUN/progress/<stage>.json and RUN/progress/current.json and
  prints it.
* Restarts crashed workers. A worker that hits CUDA OOM exits with code 75;
  its GPU then runs one worker fewer.
* After a round, rescans the files and runs extra rounds for anything still
  missing (failed units are retried), up to --retry-rounds.
* One orchestrator per run dir (RUN/orchestrator.pid). SIGINT/SIGTERM stops
  the workers cleanly; completed work stays on disk and a rerun resumes.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ep_runtime as rt  # noqa: E402

DEFAULT_GB = {"text": 9.0, "tts": 12.0, "align": 3.0}
DEFAULT_MAX_PER_GPU = {"text": 4, "tts": 4, "align": 2}
EXIT_OOM = 75


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--stage", choices=("text", "tts", "align"), required=True)
    p.add_argument("--per-worker-gb", type=float, default=None)
    p.add_argument("--max-workers-per-gpu", type=int, default=None)
    p.add_argument("--workers-per-gpu", type=int, default=None, help="Force N workers on every GPU")
    p.add_argument("--gpus", type=str, default=None, help="Comma list of GPU indices to use (default: all)")
    p.add_argument("--retry-rounds", type=int, default=2)
    p.add_argument("--max-restarts", type=int, default=3)
    p.add_argument("--poll-sec", type=float, default=15.0)
    p.add_argument("--only-ids", type=Path, default=None)
    return p.parse_args()


# ---------------------------------------------------------------------------
# Unit accounting (filesystem truth)
# ---------------------------------------------------------------------------


def _ids_filter(only_ids: Path | None):
    return set(json.loads(only_ids.read_text())) if only_ids else None


def scan_units(run_dir: Path, stage: str, only_ids: Path | None) -> tuple[int, int, list[str]]:
    """Return (total, done, missing_ids) for a stage from files on disk."""
    cfg = json.loads((run_dir / "run_config.json").read_text())
    keep = _ids_filter(only_ids)
    if stage == "text":
        plan = rt.read_jsonl(run_dir / "plan" / "users_plan.jsonl", tolerant=False)
        ids = [u["user_id"] for u in plan]
        done = set()
        for p in sorted((run_dir / "text_ckpt").glob("*.jsonl")):
            done.update(r["user"]["user_id"] for r in rt.read_jsonl(p))
    elif stage == "tts":
        work = Path(cfg["work_dir"])
        ids = [r["id"] for r in rt.read_jsonl(work / "dialogues.jsonl", tolerant=False)]
        names = set(os.listdir(work / "stereo_wav")) if (work / "stereo_wav").exists() else set()
        done = {i for i in ids if f"{i}.wav" in names and f"{i}.json" in names}
    else:
        layout = json.loads((run_dir / "layout.json").read_text())
        out = Path(layout["output_dir"])
        ids = list(layout.get("order") or sorted(layout["samples"]))
        listing: dict[str, set] = {}
        done = set()
        for sid in ids:
            rel = layout["samples"][sid]["json"]
            d = os.path.dirname(rel)
            if d not in listing:
                listing[d] = set(os.listdir(out / d)) if (out / d).exists() else set()
            if os.path.basename(rel) in listing[d]:
                done.add(sid)
    if keep is not None:
        ids = [i for i in ids if i in keep]
    missing = [i for i in ids if i not in done]
    return len(ids), len(ids) - len(missing), missing


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------


class Orchestrator:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.run_dir = a.run_dir.resolve()
        self.stage = a.stage
        self.log = rt.setup_logging(f"orchestrator.{self.stage}", self.run_dir / "logs" / f"orchestrator_{self.stage}.log")
        self.procs: dict[int, dict] = {}
        self.stopping = False
        self.pidfile = self.run_dir / "orchestrator.pid"

    # -- lock ------------------------------------------------------------- #
    def acquire(self) -> None:
        other = rt.read_pidfile(self.pidfile)
        if other and other != os.getpid() and rt.pid_is(other, "ep_orchestrator.py"):
            raise SystemExit(f"Another orchestrator (pid {other}) is running for {self.run_dir}. "
                             "Attach to its progress instead of starting a second one.")
        rt.atomic_write_text(self.pidfile, f"{os.getpid()} {self.stage}\n")

    def release(self) -> None:
        if rt.read_pidfile(self.pidfile) == os.getpid():
            self.pidfile.unlink(missing_ok=True)

    # -- workers ---------------------------------------------------------- #
    def plan(self) -> list[dict]:
        gpus = rt.gpu_inventory()
        if self.a.gpus:
            keep = {int(x) for x in self.a.gpus.split(",") if x.strip()}
            gpus = [g for g in gpus if g["index"] in keep]
        for g in gpus:
            self.log.info("GPU %d: %s cc=%s total=%dMB free=%dMB", g["index"], g["name"],
                          g["compute_cap"], g["memory_total_mb"], g["memory_free_mb"])
        if not gpus:
            self.log.warning("No CUDA GPU found: running 1 CPU worker (very slow for TTS).")
        per_gb = self.a.per_worker_gb or DEFAULT_GB[self.stage]
        max_per = self.a.max_workers_per_gpu or DEFAULT_MAX_PER_GPU[self.stage]
        plan = rt.plan_workers(gpus, per_worker_gb=per_gb, max_per_gpu=max_per,
                               override_per_gpu=self.a.workers_per_gpu)
        self.log.info("worker plan (%d workers, %.1f GB each): %s", len(plan), per_gb,
                      ", ".join(f"w{w['worker_id']}->gpu{w['gpu']}" for w in plan))
        return plan

    def env_for(self, w: dict) -> dict:
        env = dict(os.environ)
        if w["gpu"] is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(w["gpu"])
        else:
            env["CUDA_VISIBLE_DEVICES"] = ""
        t = str(w["threads"])
        env.update({
            "OMP_NUM_THREADS": t, "MKL_NUM_THREADS": t, "OPENBLAS_NUM_THREADS": t,
            "TOKENIZERS_PARALLELISM": "false",
            "PYTORCH_CUDA_ALLOC_CONF": env.get("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True"),
            "PYTHONUNBUFFERED": "1",
        })
        env.setdefault("HF_HUB_OFFLINE", "1")  # models are pre-downloaded by the notebook
        return env

    def launch(self, w: dict, num_workers: int) -> None:
        cmd = [sys.executable, str(HERE / "ep_worker.py"), "--stage", self.stage,
               "--run-dir", str(self.run_dir), "--worker-id", str(w["worker_id"]),
               "--num-workers", str(num_workers)]
        if self.a.only_ids:
            cmd += ["--only-ids", str(self.a.only_ids)]
        log_path = self.run_dir / "logs" / f"{self.stage}_worker_{w['worker_id']:02d}.stdout.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(log_path, "ab")
        kw = {}
        if os.name != "nt":
            kw["start_new_session"] = True
        p = subprocess.Popen(cmd, stdout=fh, stderr=subprocess.STDOUT, env=self.env_for(w), cwd=str(HERE), **kw)
        self.procs[w["worker_id"]] = {"proc": p, "w": w, "fh": fh, "restarts": self.procs.get(w["worker_id"], {}).get("restarts", 0)}
        self.log.info("started worker %d (pid %d) on gpu %s", w["worker_id"], p.pid, w["gpu"])

    def stop_all(self, sig=signal.SIGTERM, wait: float = 60.0) -> None:
        for slot in self.procs.values():
            p = slot["proc"]
            if p.poll() is None:
                try:
                    if os.name != "nt":
                        os.killpg(p.pid, sig)
                    else:
                        p.terminate()
                except Exception:
                    pass
        t0 = time.time()
        while time.time() - t0 < wait and any(s["proc"].poll() is None for s in self.procs.values()):
            time.sleep(1)
        for slot in self.procs.values():
            if slot["proc"].poll() is None:
                try:
                    if os.name != "nt":
                        os.killpg(slot["proc"].pid, signal.SIGKILL)
                    else:
                        slot["proc"].kill()
                except Exception:
                    pass

    def _on_signal(self, signum, _frame) -> None:
        self.log.warning("signal %s: stopping workers (finished work is kept)", signum)
        self.stopping = True

    # -- progress --------------------------------------------------------- #
    def worker_statuses(self) -> list[dict]:
        out = []
        for p in sorted((self.run_dir / "status").glob(f"{self.stage}_worker_*.json")):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                pass
        return out

    def run(self) -> int:
        self.acquire()
        signal.signal(signal.SIGTERM, self._on_signal)
        signal.signal(signal.SIGINT, self._on_signal)
        try:
            return self._run()
        finally:
            self.stop_all(wait=30)
            for s in self.procs.values():
                s["fh"].close()
            self.release()

    def _run(self) -> int:
        removed = rt.cleanup_tmp_files(self.run_dir)
        cfg = json.loads((self.run_dir / "run_config.json").read_text())
        removed += rt.cleanup_tmp_files(Path(cfg["work_dir"]))
        if self.stage == "align":
            removed += rt.cleanup_tmp_files(Path(json.loads((self.run_dir / "layout.json").read_text())["output_dir"]))
        if removed:
            self.log.info("removed %d stale temp files from interrupted writes", removed)
        status_dir = self.run_dir / "status"
        status_dir.mkdir(parents=True, exist_ok=True)
        for p in status_dir.glob(f"{self.stage}_worker_*.json"):
            p.unlink()

        total, done0, missing = scan_units(self.run_dir, self.stage, self.a.only_ids)
        prog = rt.Progress(self.stage, total, done0, self.run_dir / "progress" / f"{self.stage}.json")
        self.log.info("stage=%s total=%d already_done=%d remaining=%d", self.stage, total, done0, len(missing))
        if not missing:
            prog.extra = {"state": "complete"}
            self._publish(prog)
            return 0

        plan = self.plan()
        gpu_caps: dict = {}
        for w in plan:
            gpu_caps[w["gpu"]] = gpu_caps.get(w["gpu"], 0) + 1
        rounds = 0
        last_scan = time.time()
        while True:
            rounds += 1
            active = []
            used: dict = {}
            for w in plan:
                if used.get(w["gpu"], 0) < gpu_caps.get(w["gpu"], 0):
                    used[w["gpu"]] = used.get(w["gpu"], 0) + 1
                    active.append(w)
            for i, w in enumerate(active):
                w["worker_id"] = i
            for p in status_dir.glob(f"{self.stage}_worker_*.json"):
                p.unlink()
            self.procs = {}
            for w in active:
                self.launch(w, len(active))
            self.log.info("round %d: %d workers", rounds, len(active))
            base_done = prog.completed
            failed_before = prog.failed
            carry_done = 0  # work finished by worker incarnations that were restarted
            carry_failed = 0
            while not self.stopping:
                time.sleep(self.a.poll_sec)
                sts = self.worker_statuses()
                prog.session_done = (base_done - done0) + carry_done + sum(int(s.get("done", 0)) for s in sts)
                prog.failed = failed_before + carry_failed + sum(int(s.get("failed", 0)) for s in sts)
                prog.extra = {
                    "state": "running", "round": rounds,
                    "workers": [
                        {k: s.get(k) for k in ("worker_id", "gpu", "pid", "state", "done", "failed",
                                               "skipped_existing", "assigned", "current", "rate_per_hour",
                                               "last_error")}
                        for s in sts
                    ],
                }
                if time.time() - last_scan > 600:  # periodic filesystem truth
                    _, d_now, _ = scan_units(self.run_dir, self.stage, self.a.only_ids)
                    prog.session_done = max(prog.session_done, d_now - done0)
                    last_scan = time.time()
                self._publish(prog)
                alive = 0
                for wid, slot in list(self.procs.items()):
                    rc = slot["proc"].poll()
                    if rc is None:
                        alive += 1
                        continue
                    if rc == 0 or slot.get("handled"):
                        continue
                    slot["handled"] = True
                    g = slot["w"]["gpu"]
                    if rc == EXIT_OOM:
                        gpu_caps[g] = max(1, gpu_caps.get(g, 1) - 1)
                        self.log.warning("worker %d hit CUDA OOM on gpu %s; gpu now runs %d workers next round",
                                         wid, g, gpu_caps[g])
                    elif slot["restarts"] < self.a.max_restarts:
                        restarts = slot["restarts"] + 1
                        self.log.warning("worker %d exited rc=%s; restart %d/%d", wid, rc, restarts, self.a.max_restarts)
                        st_path = status_dir / f"{self.stage}_worker_{wid:02d}.json"
                        try:
                            st = json.loads(st_path.read_text())
                            carry_done += int(st.get("done", 0))
                            carry_failed += int(st.get("failed", 0))
                            st_path.unlink()
                        except Exception:
                            pass
                        slot["fh"].close()
                        time.sleep(5)
                        self.launch(slot["w"], len(active))
                        self.procs[wid]["restarts"] = restarts
                        alive += 1
                    else:
                        self.log.error("worker %d exited rc=%s; restart budget used", wid, rc)
                if alive == 0:
                    break
            if self.stopping:
                self.stop_all()
                prog.extra["state"] = "stopped"
                self._publish(prog)
                self.log.warning("stopped by signal. Rerun to resume.")
                return 130
            _, d_now, missing = scan_units(self.run_dir, self.stage, self.a.only_ids)
            prog.session_done = d_now - done0
            self._publish(prog)
            if not missing:
                prog.extra["state"] = "complete"
                self._publish(prog)
                self.log.info("stage %s complete: %d/%d", self.stage, d_now, total)
                return 0
            if rounds > self.a.retry_rounds:
                prog.extra["state"] = "incomplete"
                prog.extra["missing_sample"] = missing[:50]
                self._publish(prog)
                self.log.error("stage %s incomplete after %d rounds: %d missing (see failures/)", self.stage,
                               rounds, len(missing))
                return 2
            self.log.warning("round %d left %d units; retrying them", rounds, len(missing))
            for s in self.procs.values():
                s["fh"].close()

    def _publish(self, prog: rt.Progress) -> None:
        snap = prog.save()
        rt.atomic_write_json(self.run_dir / "progress" / "current.json", snap)
        self.log.info(prog.line())


def main() -> None:
    a = parse_args()
    sys.exit(Orchestrator(a).run())


if __name__ == "__main__":
    main()
