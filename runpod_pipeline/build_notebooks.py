#!/usr/bin/env python3
"""Build the two RunPod notebooks from the modules in this folder.

  python runpod_pipeline/build_notebooks.py

Writes emotionplex_runpod_full_pipeline.ipynb and
emotionplex_extend_six_emotions.ipynb at the workspace root. The ep_*.py
sources are embedded as %%writefile cells, so each notebook is
self-contained and installs the modules into the freshly cloned repository.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
MODULES = ["ep_runtime.py", "ep_emotions.py", "ep_mms_align.py", "ep_worker.py",
           "ep_orchestrator.py", "ep_dataset.py", "ep_generate_extended.py"]


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text.strip("\n"))}


def code(text: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": _lines(text.strip("\n"))}


def _lines(text: str) -> list[str]:
    parts = text.split("\n")
    return [p + "\n" for p in parts[:-1]] + [parts[-1]]


def notebook(cells: list[dict]) -> dict:
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "pygments_lexer": "ipython3"},
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


# ---------------------------------------------------------------------------
# Shared cells
# ---------------------------------------------------------------------------

HELPERS = r'''
# ============================ HELPERS (re-run after every kernel restart) ============================
import os, sys, json, time, shlex, shutil, signal, subprocess, datetime
from pathlib import Path

for _d in (RUN_ROOT, LOG_DIR, STATE_DIR, CACHE_DIR, HF_HOME, TORCH_HOME):
    Path(_d).mkdir(parents=True, exist_ok=True)

os.environ.update({
    "HF_HOME": str(HF_HOME), "TORCH_HOME": str(TORCH_HOME),
    "UV_CACHE_DIR": str(CACHE_DIR / "uv"), "UV_PYTHON_INSTALL_DIR": str(CACHE_DIR / "uv-python"),
    "PIP_CACHE_DIR": str(CACHE_DIR / "pip"), "PYTHONUNBUFFERED": "1", "TOKENIZERS_PARALLELISM": "false",
})
if HF_TOKEN:
    os.environ["HF_TOKEN"] = HF_TOKEN

VENV_PY = VENV_DIR / "bin" / "python"
EP_DIR = str(REPO_DIR / "dataset")          # cloned repo's dataset/ folder (pipeline modules live here)
NOTEBOOK_LOG = LOG_DIR / "notebook.log"
_CHILDREN = globals().get("_CHILDREN", [])


def log(msg, level="INFO"):
    line = f"{datetime.datetime.now():%Y-%m-%d %H:%M:%S} | {level:<7} | {msg}"
    print(line, flush=True)
    with open(NOTEBOOK_LOG, "a") as f:
        f.write(line + "\n")


def sh(cmd, log_file=None, env=None, cwd=None, check=True, quiet=False):
    """Run a command, stream its output live, and tee it to a log file."""
    shell = isinstance(cmd, str)
    if not shell:
        cmd = [str(c) for c in cmd]
    shown = cmd if shell else " ".join(shlex.quote(c) for c in cmd)
    log(f"$ {shown}")
    log_file = Path(log_file or NOTEBOOK_LOG)
    log_file.parent.mkdir(parents=True, exist_ok=True)
    tail = []
    with open(log_file, "a") as lf:
        lf.write(f"\n### {datetime.datetime.now():%Y-%m-%d %H:%M:%S} $ {shown}\n")
        p = subprocess.Popen(cmd, shell=shell, cwd=cwd, env={**os.environ, **(env or {})},
                             stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                             executable="/bin/bash" if shell else None)
        for line in p.stdout:
            lf.write(line)
            lf.flush()
            if not quiet:
                print(line, end="", flush=True)
            tail = (tail + [line])[-40:]
        rc = p.wait()
    if check and rc != 0:
        raise RuntimeError(f"command failed (exit {rc}): {shown}\n--- last output ---\n" + "".join(tail[-20:]))
    return rc


def vpy(*args, **kw):
    """Run the pipeline venv's python inside the cloned repo's dataset/ folder."""
    return sh([VENV_PY, *args], cwd=EP_DIR, **kw)


def ep(*args, **kw):
    """ep_dataset.py subcommand."""
    return vpy(f"{EP_DIR}/ep_dataset.py", *args, **kw)


def mark_done(name, **info):
    (STATE_DIR / f"{name}.json").write_text(json.dumps({"done_at": datetime.datetime.now().isoformat(), **info}, indent=2))


def is_done(name):
    return (STATE_DIR / f"{name}.json").exists()


def gpu_args(stage):
    gb = {"text": TEXT_WORKER_GB, "tts": TTS_WORKER_GB, "align": ALIGN_WORKER_GB}[stage]
    args = ["--per-worker-gb", gb, "--max-workers-per-gpu", MAX_WORKERS_PER_GPU, "--retry-rounds", RETRY_ROUNDS]
    if WORKERS_PER_GPU_OVERRIDE:
        args += ["--workers-per-gpu", WORKERS_PER_GPU_OVERRIDE]
    if USE_GPUS:
        args += ["--gpus", USE_GPUS]
    return args


# ---------------- background stages with live progress ----------------
def _alive(pid):
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    try:
        with open(f"/proc/{pid}/stat") as f:
            if f.read().split()[2] == "Z":
                try:
                    os.waitpid(pid, os.WNOHANG)
                except ChildProcessError:
                    pass
                return False
        with open(f"/proc/{pid}/cmdline", "rb") as f:
            return b"ep_orchestrator.py" in f.read()
    except OSError:
        return True


def _orch_pid(run_dir):
    try:
        return int((Path(run_dir) / "orchestrator.pid").read_text().split()[0])
    except Exception:
        return None


def start_stage(run_dir, stage, *extra):
    """Start the multi-GPU orchestrator in the background (or attach if already running)."""
    run_dir = Path(run_dir)
    pid = _orch_pid(run_dir)
    if pid and _alive(pid):
        log(f"an orchestrator is already running for {run_dir} (pid {pid}); attaching to it")
        return pid
    (run_dir / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "progress" / f"{stage}.json").unlink(missing_ok=True)
    cmd = [str(VENV_PY), f"{EP_DIR}/ep_orchestrator.py", "--run-dir", str(run_dir), "--stage", stage, *map(str, extra)]
    logf = open(run_dir / "logs" / f"orchestrator_{stage}.stdout.log", "ab")
    p = subprocess.Popen(cmd, cwd=EP_DIR, stdout=logf, stderr=subprocess.STDOUT, env=os.environ.copy(),
                         start_new_session=True)
    _CHILDREN.append(p)
    log(f"started '{stage}' orchestrator (pid {p.pid}); log: {run_dir / 'logs' / f'orchestrator_{stage}.log'}")
    return p.pid


def _bar(pct, width=40):
    n = int(round(width * pct / 100.0))
    return "█" * n + "░" * (width - n)


def render_progress(s):
    pct = float(s.get("percent", 0.0))
    lines = [
        f"stage: {s.get('stage')}   state: {s.get('state')}   round: {s.get('round', '-')}   updated: {s.get('updated_at')}",
        f"[{_bar(pct)}] {pct:5.1f}%",
        f"total {s.get('total', 0):,} | completed {s.get('completed', 0):,} (this session {s.get('completed_this_session', 0):,}) "
        f"| remaining {s.get('remaining', 0):,} | failed attempts {s.get('failed', 0):,}",
        f"elapsed {s.get('elapsed')} | rate {s.get('rate_per_hour', 0):,.0f}/h | ETA {s.get('eta')}",
    ]
    ws = s.get("workers") or []
    if ws:
        lines += ["", f"{'wkr':>3} {'gpu':>3} {'state':<9} {'done':>7} {'fail':>5} {'skip':>7} {'rate/h':>8}  current"]
        for w in ws:
            lines.append(f"{w.get('worker_id', ''):>3} {str(w.get('gpu', '')):>3} {str(w.get('state', '')):<9} "
                         f"{w.get('done', 0):>7} {w.get('failed', 0):>5} {w.get('skipped_existing', 0):>7} "
                         f"{(w.get('rate_per_hour') or 0):>8.0f}  {w.get('current') or ''}")
        for w in [w for w in ws if w.get("last_error")][:3]:
            lines.append(f"  last error (worker {w.get('worker_id')}): {str(w['last_error'])[:200]}")
    return "\n".join(lines)


def monitor(run_dir, stage, every=10):
    """Live progress until the stage ends. Interrupting only detaches the monitor."""
    from IPython.display import display, Pretty
    run_dir = Path(run_dir)
    prog = run_dir / "progress" / f"{stage}.json"
    handle = display(Pretty(f"waiting for '{stage}' progress ..."), display_id=True)
    snap = None
    try:
        while True:
            pid = _orch_pid(run_dir)
            if prog.exists():
                try:
                    snap = json.loads(prog.read_text())
                    handle.update(Pretty(render_progress(snap)))
                except Exception:
                    pass
            if not (pid and _alive(pid)):
                time.sleep(2)
                if prog.exists():
                    snap = json.loads(prog.read_text())
                    handle.update(Pretty(render_progress(snap)))
                break
            time.sleep(every)
    except KeyboardInterrupt:
        log("monitor detached - the stage keeps running in the background. Re-run the cell to re-attach, "
            "or call stop_stage(RUN_DIR) to stop it (finished work is kept).", "WARNING")
        return None
    if not snap or snap.get("state") != "complete":
        tail = ""
        lf = run_dir / "logs" / f"orchestrator_{stage}.log"
        if lf.exists():
            tail = "".join(lf.read_text(errors="replace").splitlines(True)[-25:])
        raise RuntimeError(f"stage '{stage}' ended with state={snap and snap.get('state')}. Failed units are listed in "
                           f"{run_dir / 'failures'}. Re-run this cell to resume (finished work is skipped).\n{tail}")
    log(f"stage '{stage}' complete: {snap['completed']:,}/{snap['total']:,} in {snap['elapsed']}")
    return snap


def run_stage(run_dir, stage, *extra, every=10):
    start_stage(run_dir, stage, *extra)
    time.sleep(3)
    return monitor(run_dir, stage, every=every)


def stop_stage(run_dir, timeout=180):
    """Stop a running stage cleanly (SIGTERM -> workers stop; completed files stay)."""
    pid = _orch_pid(run_dir)
    if not (pid and _alive(pid)):
        log("no orchestrator running")
        return
    os.kill(pid, signal.SIGTERM)
    t0 = time.time()
    while _alive(pid) and time.time() - t0 < timeout:
        time.sleep(2)
    log("stopped" if not _alive(pid) else f"orchestrator {pid} still alive after {timeout}s")


def show_status(run_dir):
    """Print every stage's last saved progress for a run directory."""
    for p in sorted((Path(run_dir) / "progress").glob("*.json")):
        if p.name != "current.json":
            print(render_progress(json.loads(p.read_text())), "\n")


log(f"helpers ready | repo={REPO_DIR} | venv={VENV_DIR} | run={RUN_ROOT}")
'''

SYSTEM_CHECK = r'''
# ============================ SYSTEM CHECK ============================
import platform
log(f"python {platform.python_version()} | {platform.platform()} | CPUs: {os.cpu_count()}")
try:
    mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1024**3
    log(f"RAM: {mem_gb:.1f} GB")
except Exception:
    pass
if shutil.which("nvidia-smi"):
    sh("nvidia-smi --query-gpu=index,name,memory.total,memory.free,compute_cap,driver_version --format=csv")
else:
    log("nvidia-smi not found: no NVIDIA GPU visible. Generation would fall back to CPU (impractically slow).", "WARNING")
for tool in ("git", "curl"):
    log(f"{tool}: {shutil.which(tool) or 'MISSING'}")
du = shutil.disk_usage(WORKSPACE)
log(f"disk {WORKSPACE}: free {du.free / 1024**3:.1f} GB of {du.total / 1024**3:.1f} GB")
if du.free / 1024**3 < MIN_FREE_DISK_GB:
    log(f"less than {MIN_FREE_DISK_GB} GB free on {WORKSPACE}; see the disk estimate above", "WARNING")
'''

CLONE = r'''
# ============================ CLONE THE ORIGINAL REPOSITORY ============================
if not (REPO_DIR / ".git").exists():
    sh(["git", "clone", REPO_URL, REPO_DIR], log_file=LOG_DIR / "setup.log")
else:
    log(f"repository already cloned at {REPO_DIR}")
    sh(["git", "-C", REPO_DIR, "fetch", "--all", "--tags"], log_file=LOG_DIR / "setup.log", check=False)
if REPO_COMMIT:
    sh(["git", "-C", REPO_DIR, "checkout", "--quiet", REPO_COMMIT], log_file=LOG_DIR / "setup.log")
head = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
log(f"repository HEAD = {head}")
if REPO_COMMIT and head != REPO_COMMIT:
    raise RuntimeError(f"expected commit {REPO_COMMIT}, got {head}")
sh(["git", "-C", REPO_DIR, "log", "-3", "--format=%h %ad %s", "--date=short"])
sh(f"cd {shlex.quote(str(REPO_DIR))} && find . -path ./.git -prune -o -type f -print | sort")
'''

ANALYZE_CODE = r'''
# ============================ ANALYZE THE ORIGINAL SOURCE CODE ============================
# Static analysis (AST) of the generator the dataset was made with. Nothing is
# assumed: constants, CLI arguments, functions and requirements are read from the
# cloned files, and every function the RunPod workers call is checked here.
import ast, urllib.request

GEN = REPO_DIR / "dataset" / "generate_dataset_multi_spk.py"
DUAL = REPO_DIR / "dataset" / "generate_dataset_dual_spk.py"
tree = ast.parse(GEN.read_text())
consts, funcs, cli = {}, {}, []
for node in tree.body:
    if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
        try:
            consts[node.targets[0].id] = ast.literal_eval(node.value)
        except Exception:
            consts[node.targets[0].id] = ast.unparse(node.value)
    elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
        try:
            consts[node.target.id] = ast.literal_eval(node.value)
        except Exception:
            consts[node.target.id] = ast.unparse(node.value)
    elif isinstance(node, ast.FunctionDef):
        funcs[node.name] = [a.arg for a in node.args.args + node.args.kwonlyargs]
for n in ast.walk(tree):
    if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "add_argument":
        flags = " ".join(a.value for a in n.args if isinstance(a, ast.Constant))
        kw = {k.arg: ast.unparse(k.value) for k in n.keywords if k.arg in ("default", "type", "choices", "action")}
        cli.append((flags, kw.get("default", kw.get("action", "")), kw.get("type", "")))

print("== key constants in generate_dataset_multi_spk.py ==")
for k in ["SAMPLE_RATE", "GAP_SEC", "PAD_PRE_MAX_SEC", "PAD_POST_MAX_SEC", "ROOMTONE_DBFS", "ROOMTONE_CROSSFADE_SEC",
          "TTS_REPO", "LLM_REPO", "EMOTIONS", "TTS_EMOTION_CHOICES", "TTS_TAG_PREFIX", "SFX_PROB", "SFX_PROB_MID_TURN",
          "SFX_CHOICES", "SPEAKER_AGENT", "SPEAKER_USER", "DEFAULT_TEXT_PROMPT", "DEFAULT_VOICE_DIR", "DEFAULT_ROOMTONE"]:
    print(f"  {k:24s} = {consts.get(k)!r}")
print(f"  {'TOPIC_BANK':24s} = {len(consts['TOPIC_BANK'])} topics")
print(f"  {'MAPPING_HINTS':24s} = {len(consts['MAPPING_HINTS'])} curr->res hints")
print("\n== command-line arguments (flag | default | type) ==")
for flags, default, typ in cli:
    print(f"  {flags:28s} | {default:40.40s} | {typ}")

# Functions (and parameters) the RunPod workers call on the imported original module.
REQUIRED = {
    "user_id_for": ["curr", "index"], "duplex_id_for": ["curr", "res", "index"], "topic_for": ["curr", "index"],
    "generate_user_line": ["model", "tokenizer", "curr_emotion", "topic", "seed"],
    "generate_agent_reply": ["model", "tokenizer", "user_text", "curr_emotion", "res_emotion", "seed"],
    "load_tts": ["tts_repo", "device"], "resolve_voices": ["args", "model", "tokenizer"],
    "load_voice_dir": ["voice_dir"], "pick_voice_pair": ["voices", "user_id"],
    "ensure_user_wav": ["model", "tokenizer", "user", "user_voice", "turns_dir", "args", "cand_dir"],
    "synthesize_agent_wav": ["model", "tokenizer", "sample", "agent_voice", "turns_dir", "args", "cand_dir", "force"],
    "synthesize_turn": ["model", "tokenizer", "text", "voice", "base_seed", "best_of_two"],
    "compose_duplex_stereo": ["user_wav", "agent_wav", "gap_sec", "roomtone", "rng", "pad_pre_max_sec", "pad_post_max_sec", "roomtone_dbfs"],
    "_rng_for_sample": ["seed", "sample_id"], "build_sidecar": ["sample", "wav_path", "user_path", "agent_path", "text_prompt", "agent_voice", "user_voice", "roomtone_path", "roomtone_dbfs"],
    "format_text_prompt": ["template", "res_emotion"], "balanced_emotion_split": ["rows", "val_fraction", "seed"],
    "write_manifests": ["out_dir", "all_rows", "mapping_stats", "val_fraction", "seed"],
    "wrap_emotion_tag": ["emotion", "text", "seed_key"], "validate_utterance": ["text", "emotion", "max_chars"],
    "tokenize_words": ["text"], "proportional_word_timings": ["words", "start", "end"],
    "score_tts_candidate": ["wav", "text", "sr"], "load_mono": ["path", "target_sr"], "write_wav": ["path", "wav", "sr"],
    "load_dialogues_jsonl": ["path"], "load_users_jsonl": ["path"], "duplex_index": ["sample_id"],
    "_fallback_user_line": ["emotion", "topic"], "_fallback_agent_reply": ["curr_emotion", "res_emotion"],
    "pick_device": ["explicit"], "free_memory": [], "main": [],
}
problems = [f"{f}: missing" for f in REQUIRED if f not in funcs]
problems += [f"{f}: parameter {p!r} missing" for f, ps in REQUIRED.items() if f in funcs for p in ps if p not in funcs[f]]
if tuple(consts["EMOTIONS"]) != ("happy", "sad", "angry", "neutral"):
    problems.append(f"EMOTIONS changed upstream: {consts['EMOTIONS']}")
if "happy/sad/angry/neutral" not in consts["USER_SYSTEM_PROMPT"] or "happy/sad/angry/neutral" not in consts["AGENT_SYSTEM_PROMPT"]:
    problems.append("system prompts no longer list happy/sad/angry/neutral")
print(f"\n== {len(REQUIRED)} functions used by the RunPod workers: " + ("all present" if not problems else "PROBLEMS"))
for p in problems:
    print("  !!", p)
if problems:
    raise RuntimeError("The cloned generator differs from the analysed version; set REPO_COMMIT to the analysed commit.")

print("\n== dataset/requirements.txt ==")
print((REPO_DIR / "dataset" / "requirements.txt").read_text())
dual = ast.parse(DUAL.read_text())
dual_consts = {n.targets[0].id: n for n in dual.body if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
print("dual-speaker script: no room tone / voice pool (", "DEFAULT_VOICE_DIR" not in dual_consts, ") -> the published "
      "multi-speaker dataset comes from generate_dataset_multi_spk.py")

# The TTS checkpoint's own requirements (from its Hugging Face config).
try:
    with urllib.request.urlopen(f"https://huggingface.co/{consts['TTS_REPO']}/resolve/main/config.json", timeout=30) as r:
        tts_cfg = json.loads(r.read())
    print(f"\nTTS config: transformers_version={tts_cfg.get('transformers_version')} "
          f"audio_tokenizer_id={tts_cfg.get('audio_tokenizer_id')} sample_rate={tts_cfg.get('sample_rate')}")
    print("-> requirements.txt allows transformers>=4.51, but this checkpoint's remote code needs transformers>=5.5 "
          f"(model card). The install step pins transformers=={TRANSFORMERS_VERSION}.")
except Exception as exc:
    log(f"could not fetch TTS config ({exc}); continuing", "WARNING")
'''

INSTALL = r'''
# ============================ INSTALL DEPENDENCIES (isolated venv on /workspace) ============================
# torch/torchaudio cu128 wheels support every RunPod GPU generation incl. RTX 5090 (Blackwell, sm_120).
# The venv lives on /workspace, so it survives pod restarts and this cell then only re-verifies it.
INSTALL_LOG = LOG_DIR / "install.log"
WANT = {"python": PYTHON_VERSION, "torch": TORCH_VERSION, "torchaudio": TORCHAUDIO_VERSION,
        "transformers": TRANSFORMERS_VERSION}
PROBE = ("import json,sys,torch,torchaudio,transformers,soundfile,accelerate,huggingface_hub,numpy;"
         "print(json.dumps({'python':'%d.%d'%sys.version_info[:2],'torch':torch.__version__.split('+')[0],"
         "'torchaudio':torchaudio.__version__.split('+')[0],'transformers':transformers.__version__}))")


def venv_versions():
    if not VENV_PY.exists():
        return None
    r = subprocess.run([str(VENV_PY), "-c", PROBE], capture_output=True, text=True, timeout=600)
    try:
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception:
        return None


have = venv_versions()
if have == WANT:
    log(f"venv already complete: {have}")
else:
    log(f"installing pipeline venv (found: {have})")
    constraints = RUN_ROOT / "constraints.txt"
    constraints.write_text(f"torch=={TORCH_VERSION}\ntorchaudio=={TORCHAUDIO_VERSION}\n")
    reqs = [f"transformers=={TRANSFORMERS_VERSION}", "huggingface_hub[hf_xet]"]
    try:
        sh([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "uv"], log_file=INSTALL_LOG)
        UV = [sys.executable, "-m", "uv"]
        sh([*UV, "venv", "--allow-existing", "--seed", "--python", PYTHON_VERSION, VENV_DIR], log_file=INSTALL_LOG)
        sh([*UV, "pip", "install", "--python", VENV_PY, f"torch=={TORCH_VERSION}",
            f"torchaudio=={TORCHAUDIO_VERSION}", "--index-url", TORCH_INDEX_URL], log_file=INSTALL_LOG)
        sh([*UV, "pip", "install", "--python", VENV_PY, "-r", REPO_DIR / "dataset" / "requirements.txt",
            *reqs, "-c", constraints], log_file=INSTALL_LOG)
    except RuntimeError as exc:
        log(f"uv path failed ({exc}); falling back to python -m venv + pip", "WARNING")
        base = shutil.which(f"python{PYTHON_VERSION}") or sys.executable
        sh([base, "-m", "venv", VENV_DIR], log_file=INSTALL_LOG)
        sh([VENV_PY, "-m", "pip", "install", "-q", "--upgrade", "pip"], log_file=INSTALL_LOG)
        sh([VENV_PY, "-m", "pip", "install", f"torch=={TORCH_VERSION}", f"torchaudio=={TORCHAUDIO_VERSION}",
            "--index-url", TORCH_INDEX_URL], log_file=INSTALL_LOG)
        sh([VENV_PY, "-m", "pip", "install", "-r", REPO_DIR / "dataset" / "requirements.txt", *reqs,
            "-c", constraints], log_file=INSTALL_LOG)
    have = venv_versions()
    log(f"installed: {have}")
    if not have or any(have[k] != WANT[k] for k in ("torch", "torchaudio", "transformers")):
        raise RuntimeError(f"venv versions {have} != {WANT}; see {INSTALL_LOG}")
    if have["python"] != PYTHON_VERSION:
        log(f"venv uses python {have['python']} (wanted {PYTHON_VERSION}); the pipeline supports >=3.10", "WARNING")

# Every visible GPU must be supported by this torch build and run a bf16 matmul.
GPU_PROBE = r"""
import json, torch
out = {"cuda": torch.cuda.is_available(), "torch_cuda": torch.version.cuda, "arch_list": torch.cuda.get_arch_list(), "gpus": []}
for i in range(torch.cuda.device_count()):
    cap = torch.cuda.get_device_capability(i)
    ok = f"sm_{cap[0]}{cap[1]}" in out["arch_list"] or any(a.startswith(f"compute_{cap[0]}") for a in out["arch_list"])
    x = torch.randn(1024, 1024, device=f"cuda:{i}", dtype=torch.bfloat16)
    y = float((x @ x).float().abs().mean())
    out["gpus"].append({"index": i, "name": torch.cuda.get_device_name(i), "capability": f"{cap[0]}.{cap[1]}",
                        "supported_by_build": ok, "bf16_matmul_ok": y == y,
                        "memory_gb": round(torch.cuda.get_device_properties(i).total_memory / 1024**3, 1)})
print(json.dumps(out))
"""
r = subprocess.run([str(VENV_PY), "-c", GPU_PROBE], capture_output=True, text=True, timeout=600)
if r.returncode != 0:
    raise RuntimeError(r.stderr[-3000:])
probe = json.loads(r.stdout.strip().splitlines()[-1])
log(f"torch CUDA available={probe['cuda']} (CUDA {probe['torch_cuda']}); arch list: {probe['arch_list']}")
for g in probe["gpus"]:
    log(f"  GPU {g['index']}: {g['name']} cc={g['capability']} {g['memory_gb']} GB supported={g['supported_by_build']} bf16_ok={g['bf16_matmul_ok']}")
if not probe["cuda"]:
    log("CUDA is not available inside the venv - generation would run on CPU.", "WARNING")
elif not all(g["supported_by_build"] and g["bf16_matmul_ok"] for g in probe["gpus"]):
    raise RuntimeError("A GPU is not supported by this torch build; see the table above.")
mark_done("install", **have, gpus=[g["name"] for g in probe["gpus"]])
'''

WRITE_MODULES_MD = '''
## Add the pipeline modules to the cloned repository

The cells below write seven small modules into `emotionplex/dataset/`, next to the original
generator. They **import** `generate_dataset_multi_spk.py` and call its functions. The
original file is not edited.

| File | Purpose |
|---|---|
| `ep_runtime.py` | logging, atomic writes, crash-tolerant JSONL checkpoints, GPU planning, progress/ETA |
| `ep_emotions.py` | registers extra emotion classes (surprise, disgust) in the original module's tables |
| `ep_mms_align.py` | MMS word alignment, the post-processing pass behind `"aligner": "mms"` in the published sidecars |
| `ep_worker.py` | one GPU worker: text / TTS / align stages, sharded by user id, resumable |
| `ep_orchestrator.py` | multi-GPU scheduler, OOM back-off, retries, live `progress.json` |
| `ep_dataset.py` | source analysis, planning, Hugging Face layout, merge, verification, upload |
| `ep_generate_extended.py` | runs the original `main()` with extra emotions registered |
'''

VERIFY_MODULES = r'''
# Compile-check the modules written above.
import py_compile
for f in ["ep_runtime.py", "ep_emotions.py", "ep_mms_align.py", "ep_worker.py", "ep_orchestrator.py",
          "ep_dataset.py", "ep_generate_extended.py"]:
    py_compile.compile(f"{EP_DIR}/{f}", doraise=True)
    log(f"ok {EP_DIR}/{f}")
'''

LISTEN = r'''
# ============================ LISTEN TO A FEW CLIPS ============================
from IPython.display import Audio, display, Markdown

def show_clip(root, sid):
    root = Path(root)
    hits = list((root / "stereo_wav").glob(f"*/{sid}.json")) or list((root / "stereo_wav").glob(f"{sid}.json"))
    if not hits:
        print("not found:", sid)
        return
    m = json.loads(hits[0].read_text())
    display(Markdown(f"**{sid}** — `{m['text_prompt']}` — {m['duration']:.2f}s, aligner={m.get('aligner')}  \n"
                     f"user ({m['styletalk']['curr_emotion']}, voice {m['voices']['user']['name']}): {m['turns'][0]['text']}  \n"
                     f"agent ({m['styletalk']['res_emotion']}, voice {m['voices']['agent']['name']}): {m['turns'][1]['text']}  \n"
                     f"agent TTS tags: `{m['tagged_text']['agent'][:120]}`"))
    display(Audio(str(hits[0].with_suffix(".wav"))))
'''


def module_cells() -> list[dict]:
    cells = [md(WRITE_MODULES_MD)]
    for name in MODULES:
        src = (HERE / name).read_text(encoding="utf-8")
        cells.append(code(f"%%writefile $EP_DIR/{name}\n{src}"))
    cells.append(code(VERIFY_MODULES))
    return cells


UPLOAD_TEMPLATE = r'''
# ============================ OPTIONAL: UPLOAD TO HUGGING FACE (asks for confirmation) ============================
UPLOAD_DIR = {upload_dir}
if not UPLOAD_TO_HF:
    log("UPLOAD_TO_HF is False - nothing uploaded. Set UPLOAD_TO_HF = True (and HF_REPO_ID) in the config cell to enable.")
else:
    if not HF_REPO_ID:
        raise RuntimeError("Set HF_REPO_ID, e.g. 'your-name/emotionplex-duplex-multispeaker'")
    if not os.environ.get("HF_TOKEN"):
        from getpass import getpass
        os.environ["HF_TOKEN"] = getpass("Hugging Face write token (input hidden): ").strip()
    # preview.jsonl must point at the repo that will host it.
    pv = UPLOAD_DIR / "preview.jsonl"
    if pv.exists():
        import re as _re
        rows = [json.loads(l) for l in pv.read_text().splitlines() if l.strip()]
        for r_ in rows:
            r_["audio"] = _re.sub(r"hf://datasets/[^@]+@", f"hf://datasets/{{HF_REPO_ID}}@", r_["audio"])
        pv.write_text("".join(json.dumps(r_) + "\n" for r_ in rows))
    n_files = sum(1 for _ in UPLOAD_DIR.rglob("*") if _.is_file())
    size_gb = sum(_.stat().st_size for _ in UPLOAD_DIR.rglob("*") if _.is_file()) / 1024**3
    print(f"About to upload {{UPLOAD_DIR}}\n  files: {{n_files:,}}  size: {{size_gb:.1f}} GB\n"
          f"  target: https://huggingface.co/datasets/{{HF_REPO_ID}} (private={{HF_PRIVATE}})\n"
          "Files already on the Hub with identical content are skipped; the upload is resumable.")
    answer = input(f"Type UPLOAD to upload to {{HF_REPO_ID}}, anything else to cancel: ").strip()
    if answer != "UPLOAD":
        log("upload cancelled")
    else:
        args = ["upload", "--dataset", UPLOAD_DIR, "--repo-id", HF_REPO_ID, "--num-workers", HF_UPLOAD_WORKERS]
        if HF_PRIVATE:
            args.append("--private")
        ep(*args, log_file=LOG_DIR / "upload.log")
        mark_done("upload", repo=HF_REPO_ID)
'''

UTILITIES = r'''
# ============================ MONITOR / RESUME / STOP (use any time) ============================
# show_status(RUN_DIR)          -> last saved progress of every stage
# monitor(RUN_DIR, "tts")       -> re-attach the live view to a running stage
# stop_stage(RUN_DIR)           -> stop the running stage cleanly (re-run its cell later to resume)
# Logs: RUN_DIR/logs/ (orchestrator_<stage>.log, <stage>_worker_NN.log), failures: RUN_DIR/failures/
show_status(RUN_DIR)
for f in sorted((RUN_DIR / "failures").glob("*.jsonl")) if (RUN_DIR / "failures").exists() else []:
    rows = [json.loads(l) for l in f.read_text().splitlines() if l.strip()]
    print(f"{f.name}: {len(rows)} failed attempts; last: {rows[-1]['unit']} -> {rows[-1]['error'][:200]}" if rows else f.name)
'''


# ---------------------------------------------------------------------------
# Notebook 1
# ---------------------------------------------------------------------------

NB1_INTRO = '''
# EmotionPlex: full original pipeline on RunPod (4 emotions)

This notebook reproduces the published dataset
[`frabonzi/emotionplex-duplex-multispeaker`](https://huggingface.co/datasets/frabonzi/emotionplex-duplex-multispeaker)
with the original generator from [`mago-research/emotionplex`](https://github.com/mago-research/emotionplex):
4 user emotions × 4 agent emotions (`happy`, `sad`, `angry`, `neutral`) × 1,500 users = **24,000 stereo clips**.

**Pipeline (as found in the code and the published data)**

1. **Text**: `Qwen/Qwen2.5-3B-Instruct` writes one user line per (emotion, index) and one reply for each agent emotion
   (`generate_user_line` / `generate_agent_reply`, seeds derived from the sample ids).
2. **Speech**: `multimodalart/higgs-audio-v3-tts-4b-transformers` (Higgs TTS 3, plus the codec
   `bosonai/higgs-audio-v2-tokenizer`) speaks each turn, cloning a voice from 241 LibriTTS-R clips. The agent and user
   voices are opposite genders and are picked by a hash of the user id. The pool must be ordered by **numeric speaker id**:
   that order reproduces every published voice pair, while the manifest order does not.
3. **Packing**: 24 kHz stereo, left = agent, right = user over a −50 dBFS classroom room tone, random 0–1 s pre/post pad,
   0.2 s gap, peak normalized to 0.95, plus a JSON sidecar (`compose_duplex_stereo` / `build_sidecar`).
4. **Release post-processing** (in the published data, not in the repo): word alignments from torchaudio
   **MMS_FA** (`"aligner": "mms"`), dataset-relative paths, and shards of 4,000 clips (stereo) and 8,000 files (turns).
   `ep_mms_align.py` reproduces it: 16 of 17 published turns checked match to float precision, and the 17th differs by
   one 20 ms frame.
5. **Splits**: the original `balanced_emotion_split` (5 % of user indices, seed 42 → 75 per mapping; 22,800 / 1,200).

**Resume.** Every stage writes each result atomically and skips finished work when it runs again. After an interruption
or pod restart, run the config and helper cells, then the stage you were on.
**Logs**: `RUN_ROOT/logs/`. **Live progress**: `RUN_ROOT/progress/*.json`. **Failures**: `RUN_ROOT/failures/`.

**Licensing.** The Higgs TTS weights are research / non-commercial (see `licenses/` in the repo). Read the repository
README's *Acceptable use* section before you train on or share the output.

**Scale.** About 30,000 TTS calls and 30,000 LLM calls. Rough estimate, not a measurement: on the order of a day on
one RTX 5090 (2 TTS workers on 32 GB), about linear in the number of GPUs. The live ETA after the first few minutes is
the number to trust. Disk: about 70 GB (models + venv ~28 GB, audio ~35 GB; the output is hard-linked).
'''

NB1_CONFIG = r'''
# ============================ CONFIGURATION ============================
import os
from pathlib import Path

WORKSPACE   = Path("/workspace")
REPO_URL    = "https://github.com/mago-research/emotionplex.git"
REPO_COMMIT = "89cc916d3510017ea54f2fe303d13df74609b27f"   # commit these notebooks were verified against (None = latest)
REPO_DIR    = WORKSPACE / "emotionplex"

EMOTIONS            = ["happy", "sad", "angry", "neutral"]
SAMPLES_PER_MAPPING = 1500      # published dataset: 1500 users per emotion (script default is 90)
SEED                = 42        # published dataset seed (reproduces pads, splits)

RUN_ROOT      = WORKSPACE / "emotionplex_runs" / "original_4emo"   # checkpoints, work audio, logs
RUN_DIR       = RUN_ROOT
OUTPUT_DIR    = WORKSPACE / "emotionplex_4emo_dataset"             # final dataset, Hugging Face layout
RESOURCES_DIR = WORKSPACE / "emotionplex_resources"                # voice prompts + room tone
RESOURCE_DATASET_REPO = "frabonzi/emotionplex-duplex-multispeaker" # source of the 241 voice clips + room tone
VENV_DIR   = WORKSPACE / "venvs" / "emotionplex"
CACHE_DIR  = WORKSPACE / ".cache"
HF_HOME    = CACHE_DIR / "huggingface"
TORCH_HOME = CACHE_DIR / "torch"
LOG_DIR    = RUN_ROOT / "logs"
STATE_DIR  = RUN_ROOT / "state"

# Software stack (verified: the TTS port needs transformers>=5.5; torch 2.8 cu128 runs on RTX 5090)
PYTHON_VERSION, TORCH_VERSION, TORCHAUDIO_VERSION = "3.11", "2.8.0", "2.8.0"
TORCH_INDEX_URL      = "https://download.pytorch.org/whl/cu128"
TRANSFORMERS_VERSION = "5.5.4"

# GPU scheduling: workers per GPU = free memory // per-worker GB (capped). 32 GB RTX 5090 -> 2 TTS workers.
TEXT_WORKER_GB, TTS_WORKER_GB, ALIGN_WORKER_GB = 9.0, 12.0, 3.0
MAX_WORKERS_PER_GPU      = 4
WORKERS_PER_GPU_OVERRIDE = None    # e.g. 3 to force three workers on every GPU
USE_GPUS                 = None    # e.g. "0,1" to use only some GPUs
RETRY_ROUNDS             = 2       # extra passes over failed units

TTS_QUALITY_RETRIES = 2       # re-sample takes the original scorer flags (empty/clipped/rate<4 or >28 chars/s); 0 = exact original
LINK_MODE           = "hardlink"   # work -> output file placement ("copy" doubles disk use)
RUN_SMOKE_TEST      = True    # first run the unmodified original script on 2 clips
MIN_FREE_DISK_GB    = 80

HF_TOKEN          = os.environ.get("HF_TOKEN", "")   # only needed for the optional upload
HF_REPO_ID        = ""        # e.g. "your-name/emotionplex-duplex-multispeaker" (also written into preview.jsonl)
UPLOAD_TO_HF      = False
HF_PRIVATE        = True
HF_UPLOAD_WORKERS = 8
'''


def build_nb1() -> dict:
    c = [md(NB1_INTRO), code(NB1_CONFIG), code(HELPERS),
         md("## 1. System check"), code(SYSTEM_CHECK),
         md("## 2. Clone the original repository"), code(CLONE),
         md("## 3. Analyze the original source code\n\nReads the actual constants, CLI defaults and function "
            "signatures from the cloned generator and stops if anything the pipeline relies on has changed."),
         code(ANALYZE_CODE),
         md("## 4. Install dependencies\n\nAn isolated Python venv on `/workspace` (survives restarts). `requirements.txt` "
            "is installed as-is, with `transformers` pinned to a version that meets the TTS checkpoint's own minimum (5.5)."),
         code(INSTALL)]
    c += module_cells()
    c += [
        md("## 5. Download models and voice resources\n\nPre-fetches the LLM, the TTS checkpoint, its codec and the MMS "
           "aligner into `/workspace/.cache`, plus the published dataset's `voice_prompts/` (241 LibriTTS-R clips) "
           "and `roomtone/`, which are small. No audio clips are downloaded. Workers then run offline."),
        code(r'''
MODELS_REPORT = STATE_DIR / "models.json"
ep("download-models", "--report", MODELS_REPORT, "--dataset-resources", RESOURCES_DIR,
   "--dataset-repo", RESOURCE_DATASET_REPO, log_file=LOG_DIR / "downloads.log")
# Every emotion / prosody / sfx tag the generator uses must be a native TTS token.
ep("check-tags", "--repo-dataset-dir", EP_DIR, log_file=LOG_DIR / "downloads.log")
'''),
        md("Install the voice clips and room tone where the original script looks for them "
           "(`dataset/voice_prompts/libritts_r/manifest.json`, `dataset/assets/roomtone/classroom.wav`), "
           "with the voice pool ordered by numeric speaker id."),
        code(r'''
ep("prepare-voices", "--voice-prompts", RESOURCES_DIR / "voice_prompts",
   "--roomtone", RESOURCES_DIR / "roomtone" / "classroom.wav", "--repo-dataset-dir", EP_DIR, "--order", "numeric",
   log_file=LOG_DIR / "setup.log")
mark_done("resources")
'''),
        md("## 6. Smoke test: the unmodified original script\n\nRuns `generate_dataset_multi_spk.py` exactly as the README "
           "describes, on 1 user × 2 agent emotions, on one GPU. This checks the whole environment through the original "
           "code path before the long run."),
        code(r'''
SMOKE_DIR = RUN_ROOT / "smoke_original"
if RUN_SMOKE_TEST:
    gpu0 = (USE_GPUS or "0").split(",")[0]
    vpy(f"{EP_DIR}/generate_dataset_multi_spk.py", "--samples-per-mapping", "1", "--curr-emotions", "happy",
        "--res-emotions", "happy,sad", "--out-dir", SMOKE_DIR, "--resume",
        env={"CUDA_VISIBLE_DEVICES": gpu0, "HF_HUB_OFFLINE": "1"}, log_file=LOG_DIR / "smoke_test.log")
    from IPython.display import Audio, display
    for w in sorted((SMOKE_DIR / "stereo_wav").glob("*.wav")):
        m = json.loads(w.with_suffix(".json").read_text())
        print(w.name, "|", m["text_prompt"], "|", m["turns"][0]["text"], "->", m["turns"][1]["text"])
        display(Audio(str(w)))
    mark_done("smoke_test")
'''),
        md("## 7. Plan the run\n\nOne entry per user (4 emotions × `SAMPLES_PER_MAPPING`), each with its 4 agent emotions. "
           "Rerunning is safe; changing generation settings for an existing run is refused, so the dataset stays consistent."),
        code(r'''
ep("plan-original", "--run-dir", RUN_DIR, "--repo-dataset-dir", EP_DIR, "--samples-per-mapping", SAMPLES_PER_MAPPING,
   "--emotions", ",".join(EMOTIONS), "--seed", SEED, "--tts-quality-retries", TTS_QUALITY_RETRIES,
   log_file=LOG_DIR / "plan.log")
'''),
        md("## 8. Text generation (Qwen, all GPUs)\n\nLive progress below. Interrupting the cell only detaches the view; the "
           "stage keeps running. Re-run the cell to re-attach or resume."),
        code(r'''
run_stage(RUN_DIR, "text", *gpu_args("text"))
ep("consolidate-text", "--run-dir", RUN_DIR, log_file=LOG_DIR / "plan.log")
sh(["head", "-n", "4", RUN_DIR / "work" / "dialogues.jsonl"])
'''),
        md("## 9. Speech generation (Higgs TTS, all GPUs)\n\nThe longest stage. Each clip is complete once its `.wav` and "
           "`.json` exist. A restart skips them and reuses finished user and agent takes."),
        code(r'''
run_stage(RUN_DIR, "tts", *gpu_args("tts"))
'''),
        md("## 10. Original-format manifests\n\nThe original script's own `--split-only` mode writes `train.jsonl`, "
           "`val.jsonl`, `manifest_by_mapping.json` and `split_manifest.json` into the work folder, exactly as the GitHub "
           "pipeline would (absolute paths, `aligner: proportional`)."),
        code(r'''
vpy(f"{EP_DIR}/generate_dataset_multi_spk.py", "--split-only", "--out-dir", RUN_DIR / "work",
    "--samples-per-mapping", SAMPLES_PER_MAPPING, "--seed", SEED, log_file=LOG_DIR / "manifests.log")
'''),
        md("## 11. Package in the Hugging Face layout\n\nAssign shards, run MMS alignment on every turn (GPU), rewrite "
           "paths to be dataset-relative, then write manifests, splits, preview, README, NOTICE, `voice_prompts/` and "
           "`roomtone/`."),
        code(r'''
ep("layout", "--run-dir", RUN_DIR, "--output", OUTPUT_DIR, "--voice-manifest-dir", RESOURCES_DIR / "voice_prompts",
   "--link-mode", LINK_MODE, log_file=LOG_DIR / "package.log")
run_stage(RUN_DIR, "align", *gpu_args("align"))
# preview.jsonl rows are hf:// links; until you choose HF_REPO_ID they point at the published repo (same paths).
ep("finalize", "--run-dir", RUN_DIR, "--resources", RESOURCES_DIR, "--hf-repo-id", HF_REPO_ID or RESOURCE_DATASET_REPO,
   log_file=LOG_DIR / "package.log")
'''),
        md("## 12. Verification\n\nStructure, sidecars (ids, texts, prompts, voices, alignments), manifests and splits "
           "(leakage, balance), the header of every WAV (24 kHz / PCM_16 / channel count / length vs sidecar), and a "
           "deep audio check of every clip (channel layout, silence, levels, the original TTS score)."),
        code(r'''
REPORT = RUN_DIR / "verify_report.json"
ep("verify", "--dataset", OUTPUT_DIR, "--run-dir", RUN_DIR, "--new-dataset", OUTPUT_DIR,
   "--expect-emotions", ",".join(EMOTIONS), "--report", REPORT, "--deep-audio", "new", log_file=LOG_DIR / "verify.log")
rep = json.loads(REPORT.read_text())
expected = {"clips": 16 * SAMPLES_PER_MAPPING}
split = json.loads((OUTPUT_DIR / "split_manifest.json").read_text())
print(f"clips: {rep['audio_headers']['stereo']:,} (expected {expected['clips']:,}); train={rep['splits']['train']:,} "
      f"val={rep['splits']['val']:,}; val indices: {split['val_indices'][:8]} ...")
if SAMPLES_PER_MAPPING == 1500:
    print("published dataset: 24,000 clips, train 22,800 / val 1,200, val indices start [68, 98, 132, 133, 134, 157, 182, 213]")
mark_done("verified", ok=rep["ok"])
'''),
        code(LISTEN + r'''
for sid in ["happy_happy_000", "sad_sad_000", "angry_neutral_001", "neutral_angry_002"]:
    show_clip(OUTPUT_DIR, sid)
'''),
        md("## 13. Optional: upload to Hugging Face\n\nUploads only when `UPLOAD_TO_HF = True` **and** you type `UPLOAD` "
           "at the prompt. Uses `upload_large_folder`, which resumes and skips files already on the Hub."),
        code(UPLOAD_TEMPLATE.format(upload_dir="OUTPUT_DIR")),
        md("## Utilities"),
        code(UTILITIES),
    ]
    return notebook(c)


# ---------------------------------------------------------------------------
# Notebook 2
# ---------------------------------------------------------------------------

NB2_INTRO = '''
# EmotionPlex: extend the four-emotion dataset with `surprise` and `disgust`

Your four-emotion dataset in `/workspace/source_dataset` is the base. **It is read-only here**: never modified, never
downloaded again. This notebook generates only the missing part of the 6 × 6 emotion grid and merges it:

| | existing users (`happy`/`sad`/`angry`/`neutral`) | new users (`surprise`/`disgust`) |
|---|---|---|
| agent `happy`/`sad`/`angry`/`neutral` | **reused** (24,000 clips) | new |
| agent `surprise`/`disgust` | new (existing user line, user audio and voices are reused) | new |

With N = 1,500 users per emotion that is **30,000 new clips** (3,000 new users × 6 replies + 6,000 existing users × 2
new replies). The merged dataset has 36 × 1,500 = **54,000 clips**.

**How the extension stays consistent with the original**

* Same generator code (imported, not rewritten), same models, seed, pad/gap/room-tone settings, voice pool and voice
  assignment rule. A reused user keeps their exact user take and both voices, so only the agent's emotion changes.
* `surprise` and `disgust` are native Higgs TTS 3 emotion tokens (`<|emotion:surprise|>`, `<|emotion:disgust|>`;
  verified against the TTS tokenizer below). The text prompt follows the dataset's template:
  `Answer with a surprise tone.` / `Answer with a disgust tone.`
* The original split rule (`balanced_emotion_split`, seed 42) picks the same validation user indices, so every
  existing clip keeps its train/val assignment and new clips of a validation user also land in validation (no leakage).
* Existing files keep their paths. New clips go into new shards after the existing ones (`stereo_wav/006…`,
  `turns/004…`), so re-uploading the merged folder to your Hub repo only adds files.

**Outputs**: new data only in `NEW_OUTPUT_DIR`, merged six-emotion dataset in `MERGED_DIR` (both hard-linked, so the
audio is stored once).

**Resume.** Every stage skips finished work. After a restart, run the config and helper cells, then continue.

**Scale.** About 33,000 TTS and 33,000 LLM calls. Rough estimate, not a measurement: on the order of a day on one
RTX 5090 (2 TTS workers), about linear in the number of GPUs. The live ETA is the number to trust. Disk: about 70 GB
free.
'''

NB2_CONFIG = r'''
# ============================ CONFIGURATION ============================
import os
from pathlib import Path

WORKSPACE   = Path("/workspace")
SOURCE_DIR  = WORKSPACE / "source_dataset"          # your existing 4-emotion dataset (read-only)
NEW_EMOTIONS = ["surprise", "disgust"]

NEW_OUTPUT_DIR = WORKSPACE / "emotionplex_surprise_disgust"   # newly generated data only (HF layout)
MERGED_DIR     = WORKSPACE / "emotionplex_six_emotions"       # final merged 6-emotion dataset
RUN_ROOT       = WORKSPACE / "emotionplex_runs" / "extend_6emo"
RUN_DIR        = RUN_ROOT
PILOT_DIR      = WORKSPACE / "emotionplex_runs" / "extend_6emo_pilot"
ANALYSIS_DIR   = RUN_ROOT / "analysis"

REPO_URL    = "https://github.com/mago-research/emotionplex.git"
REPO_COMMIT = "89cc916d3510017ea54f2fe303d13df74609b27f"   # commit these notebooks were verified against (None = latest)
REPO_DIR    = WORKSPACE / "emotionplex"
VENV_DIR    = WORKSPACE / "venvs" / "emotionplex"
CACHE_DIR   = WORKSPACE / ".cache"
HF_HOME     = CACHE_DIR / "huggingface"
TORCH_HOME  = CACHE_DIR / "torch"
LOG_DIR     = RUN_ROOT / "logs"
STATE_DIR   = RUN_ROOT / "state"

PYTHON_VERSION, TORCH_VERSION, TORCHAUDIO_VERSION = "3.11", "2.8.0", "2.8.0"
TORCH_INDEX_URL      = "https://download.pytorch.org/whl/cu128"
TRANSFORMERS_VERSION = "5.5.4"

# Higgs TTS tag prefix per new emotion. Default (ep_emotions.py): emotion tag + expressive_high, the same pattern
# as the original "sad" prefix. Override after listening to the pilot, e.g.
# {"surprise": "<|emotion:surprise|><|prosody:pitch_high|><|prosody:expressive_high|>"}
TTS_PREFIX_OVERRIDES = {}
# Word used in "Answer with a {emotion} tone." (default: the label itself, as for the original 4 classes)
TEXT_PROMPT_LABELS = {}

TEXT_WORKER_GB, TTS_WORKER_GB, ALIGN_WORKER_GB = 9.0, 12.0, 3.0
MAX_WORKERS_PER_GPU      = 4
WORKERS_PER_GPU_OVERRIDE = None
USE_GPUS                 = None
RETRY_ROUNDS             = 2

TTS_QUALITY_RETRIES  = 2          # 0 = exactly the original behaviour
LINK_MODE            = "hardlink" # how audio reaches NEW_OUTPUT_DIR / MERGED_DIR ("copy" = independent copies)
NORMALIZE_LEGACY_SIDECAR_PATHS = False  # True: rewrite old 'dataset_v4_55h/...' wav/turn paths in MERGED_DIR copies
RUN_SMOKE_TEST = True             # original main() with the new emotions on 2 clips
RUN_PILOT      = True             # short audition run (PILOT_USERS users per emotion) in PILOT_DIR
PILOT_USERS    = 2
MIN_FREE_DISK_GB = 80

HF_TOKEN          = os.environ.get("HF_TOKEN", "")
HF_REPO_ID        = ""            # your dataset repo, e.g. "your-name/emotionplex-duplex-multispeaker"
UPLOAD_TO_HF      = False
HF_PRIVATE        = True
HF_UPLOAD_WORKERS = 8
'''


def build_nb2() -> dict:
    c = [md(NB2_INTRO), code(NB2_CONFIG), code(HELPERS),
         md("## 1. System check"),
         code(SYSTEM_CHECK + r'''
if not SOURCE_DIR.exists():
    raise RuntimeError(f"{SOURCE_DIR} not found - put the existing four-emotion dataset there first")
src_gb = sum(p.stat().st_size for p in SOURCE_DIR.rglob("*") if p.is_file()) / 1024**3
log(f"source dataset: {src_gb:.1f} GB; new data needs about {src_gb * 1.25:.0f} GB + ~30 GB models/venv "
    f"(outputs are hard-linked)")
'''),
         md("## 2. Clone the original repository"), code(CLONE),
         md("## 3. Analyze the original source code\n\nThe extension reuses these exact functions and tables; the cell "
            "stops if the cloned code differs from what the pipeline was verified against."),
         code(ANALYZE_CODE + r'''
print("\nExtension points used for the new emotions (module-level tables read at call time):")
for k in ["EMOTIONS", "TTS_EMOTION_CHOICES", "TTS_TAG_PREFIX", "SFX_CHOICES"]:
    print(f"  {k}: {consts[k]!r}")
print("  MAPPING_HINTS keys:", sorted(consts["MAPPING_HINTS"])[:4], "...")
print("  topic_for() offsets topics by EMOTIONS.index(curr): surprise -> 4, disgust -> 5 (existing offsets unchanged)")
'''),
         md("## 4. Install dependencies"), code(INSTALL)]
    c += module_cells()
    c += [
        md("## 5. Download models (no dataset download)\n\nLLM, TTS checkpoint, codec and MMS aligner only. Voice prompts "
           "and room tone come from your source dataset."),
        code(r'''
ep("download-models", "--report", STATE_DIR / "models.json", log_file=LOG_DIR / "downloads.log")
'''),
        md("## 6. Analyze the existing dataset\n\nRead-only and data-driven: layout and shards, metadata files, every "
           "sidecar, emotions and mappings, contiguous indices, users and their turn files, generator parameters "
           "reproduced from the data (seed → pads, gap, timeline, text-prompt template, TTS tags), the voice pool order "
           "that reproduces every voice pair, splits re-derived with the original function, speech time compared with "
           "the README, every WAV header, and a snapshot used later to prove the source was not modified."),
        code(r'''
ep("analyze-source", "--source", SOURCE_DIR, "--repo-dataset-dir", EP_DIR, "--out", ANALYSIS_DIR,
   log_file=LOG_DIR / "analysis.log", check=False)
if not (ANALYSIS_DIR / "analysis.json").exists():
    raise RuntimeError(f"source analysis did not finish; see {LOG_DIR / 'analysis.log'}")
ANALYSIS = json.loads((ANALYSIS_DIR / "analysis.json").read_text())
if ANALYSIS["errors"]:
    raise RuntimeError("Source dataset problems (see report above):\n- " + "\n- ".join(ANALYSIS["errors"]))
N = ANALYSIS["emotions"]["samples_per_mapping"]
log(f"source OK: emotions={ANALYSIS['emotions']['labels']} N={N} layout={ANALYSIS['tree']['layout']} "
    f"voice order={ANALYSIS['voices']['best_order']}")
new_clips = len(NEW_EMOTIONS) * (len(ANALYSIS["emotions"]["labels"]) + len(NEW_EMOTIONS)) * N \
            + len(ANALYSIS["emotions"]["labels"]) * len(NEW_EMOTIONS) * N
log(f"to generate: {len(NEW_EMOTIONS) * N:,} new users, {new_clips:,} new clips; merged total "
    f"{(len(ANALYSIS['emotions']['labels']) + len(NEW_EMOTIONS)) ** 2 * N:,} clips")
'''),
        code(LISTEN + r'''
print(json.dumps({k: v for k, v in json.loads(next((SOURCE_DIR / "stereo_wav").rglob("*.json")).read_text()).items()
                  if k != "alignments"}, indent=1)[:2500])
show_clip(SOURCE_DIR, "happy_happy_000")
'''),
        md("## 7. Voice prompts, room tone and TTS tags\n\nInstall the source dataset's voice clips (in the order the "
           "analysis proved) and room tone where the generator expects them, then confirm that every tag the six "
           "emotions use is a native TTS token."),
        code(r'''
ep("prepare-voices", "--voice-prompts", SOURCE_DIR / "voice_prompts", "--roomtone", SOURCE_DIR / "roomtone" / "classroom.wav",
   "--repo-dataset-dir", EP_DIR, "--order", ANALYSIS["voices"]["best_order"], log_file=LOG_DIR / "setup.log")
ep("check-tags", "--repo-dataset-dir", EP_DIR, "--extra", ",".join(NEW_EMOTIONS),
   "--tts-prefix-overrides", json.dumps(TTS_PREFIX_OVERRIDES), log_file=LOG_DIR / "setup.log")
'''),
        md("## 8. Smoke test: original `main()` with the new emotions\n\n`ep_generate_extended.py` registers the new "
           "classes and then calls the original command line unchanged (1 surprise user → happy + disgust replies)."),
        code(r'''
SMOKE_DIR = RUN_ROOT / "smoke_extended"
if RUN_SMOKE_TEST:
    gpu0 = (USE_GPUS or "0").split(",")[0]
    vpy(f"{EP_DIR}/ep_generate_extended.py", "--extra-emotions", ",".join(NEW_EMOTIONS),
        "--tts-prefix-overrides", json.dumps(TTS_PREFIX_OVERRIDES), "--",
        "--samples-per-mapping", "1", "--curr-emotions", NEW_EMOTIONS[0], "--res-emotions", f"happy,{NEW_EMOTIONS[1]}",
        "--out-dir", SMOKE_DIR, "--resume", env={"CUDA_VISIBLE_DEVICES": gpu0, "HF_HUB_OFFLINE": "1"},
        log_file=LOG_DIR / "smoke_test.log")
    for j in sorted((SMOKE_DIR / "stereo_wav").glob("*.json")):
        show_clip(SMOKE_DIR, j.stem)
'''),
        md("## 9. Pilot audition (optional)\n\nA short run of the real pipeline (`PILOT_USERS` users per emotion) in its "
           "own folder. Listen to the new emotions. If you change `TTS_PREFIX_OVERRIDES`, re-run the config cell and "
           "this cell. The pilot folder is rebuilt each time and is not part of the dataset."),
        code(r'''
from IPython.display import Audio, display, Markdown
if RUN_PILOT:
    shutil.rmtree(PILOT_DIR, ignore_errors=True)
    ep("plan-extend", "--run-dir", PILOT_DIR, "--repo-dataset-dir", EP_DIR, "--source", SOURCE_DIR,
       "--analysis", ANALYSIS_DIR / "analysis.json", "--extra", ",".join(NEW_EMOTIONS),
       "--tts-prefix-overrides", json.dumps(TTS_PREFIX_OVERRIDES), "--text-prompt-labels", json.dumps(TEXT_PROMPT_LABELS),
       "--tts-quality-retries", TTS_QUALITY_RETRIES, "--pilot-users", PILOT_USERS, log_file=LOG_DIR / "pilot.log")
    run_stage(PILOT_DIR, "text", *gpu_args("text"))
    ep("consolidate-text", "--run-dir", PILOT_DIR, log_file=LOG_DIR / "pilot.log")
    run_stage(PILOT_DIR, "tts", *gpu_args("tts"))
    work = PILOT_DIR / "work"
    for sid in [f"{NEW_EMOTIONS[0]}_{NEW_EMOTIONS[0]}_000", f"{NEW_EMOTIONS[1]}_{NEW_EMOTIONS[1]}_000",
                f"happy_{NEW_EMOTIONS[0]}_000", f"sad_{NEW_EMOTIONS[1]}_000", f"{NEW_EMOTIONS[0]}_neutral_001",
                f"{NEW_EMOTIONS[1]}_angry_001"]:
        j = work / "stereo_wav" / f"{sid}.json"
        if j.exists():
            m = json.loads(j.read_text())
            display(Markdown(f"**{sid}** — `{m['text_prompt']}`  \nuser: {m['turns'][0]['text']}  \nagent: "
                             f"{m['turns'][1]['text']}  \ntags: `{m['tagged_text']['agent'][:110]}`"))
            display(Audio(str(j.with_suffix(".wav"))))
'''),
        md("## 10. Plan the extension\n\nExisting users get only the new agent emotions, reusing their text. New users get "
           "all six. The existing user takes are copied into the work folder so the original `ensure_user_wav()` reuses "
           "them instead of synthesizing again."),
        code(r'''
ep("plan-extend", "--run-dir", RUN_DIR, "--repo-dataset-dir", EP_DIR, "--source", SOURCE_DIR,
   "--analysis", ANALYSIS_DIR / "analysis.json", "--extra", ",".join(NEW_EMOTIONS),
   "--tts-prefix-overrides", json.dumps(TTS_PREFIX_OVERRIDES), "--text-prompt-labels", json.dumps(TEXT_PROMPT_LABELS),
   "--tts-quality-retries", TTS_QUALITY_RETRIES, log_file=LOG_DIR / "plan.log")
'''),
        md("## 11. Text generation (Qwen, all GPUs)"),
        code(r'''
run_stage(RUN_DIR, "text", *gpu_args("text"))
ep("consolidate-text", "--run-dir", RUN_DIR, log_file=LOG_DIR / "plan.log")
sh(f"grep -m 3 '_{NEW_EMOTIONS[0]}_000' {RUN_DIR / 'work' / 'dialogues.jsonl'}; "
   f"grep -m 2 'user_{NEW_EMOTIONS[1]}_000' {RUN_DIR / 'work' / 'users.jsonl'}")
'''),
        md("## 12. Speech generation (Higgs TTS, all GPUs)"),
        code(r'''
run_stage(RUN_DIR, "tts", *gpu_args("tts"))
'''),
        md("## 13. Export the new data (MMS alignment + Hugging Face layout) → `NEW_OUTPUT_DIR`"),
        code(r'''
ep("layout", "--run-dir", RUN_DIR, "--output", NEW_OUTPUT_DIR, "--source", SOURCE_DIR, "--link-mode", LINK_MODE,
   log_file=LOG_DIR / "package.log")
run_stage(RUN_DIR, "align", *gpu_args("align"))
args = ["finalize", "--run-dir", RUN_DIR]
if HF_REPO_ID:
    args += ["--hf-repo-id", HF_REPO_ID]
ep(*args, log_file=LOG_DIR / "package.log")
ep("verify", "--dataset", NEW_OUTPUT_DIR, "--run-dir", RUN_DIR, "--new-dataset", NEW_OUTPUT_DIR,
   "--external-root", SOURCE_DIR, "--report", RUN_DIR / "verify_new.json", "--deep-audio", "new",
   log_file=LOG_DIR / "verify.log")
'''),
        md("## 14. Merge → `MERGED_DIR`\n\nSource files are placed unchanged (hard links by default, byte-identical). New "
           "shards are added after them. `users.jsonl`, `dialogues.jsonl` (generator order), splits, "
           "`manifest_by_mapping.json` (existing entries kept verbatim), `preview.jsonl` and `README.md` are rebuilt for "
           "six emotions."),
        code(r'''
args = ["merge", "--source", SOURCE_DIR, "--new", NEW_OUTPUT_DIR, "--out", MERGED_DIR, "--run-dir", RUN_DIR,
        "--analysis", ANALYSIS_DIR / "analysis.json", "--link-mode", LINK_MODE]
if NORMALIZE_LEGACY_SIDECAR_PATHS:
    args.append("--normalize-legacy-paths")
if HF_REPO_ID:
    args += ["--hf-repo-id", HF_REPO_ID]
ep(*args, log_file=LOG_DIR / "merge.log")
'''),
        md("## 15. Verify the merged dataset\n\nEverything from the new-data check, applied to the full 6 × 6 grid, plus: "
           "the original train/val assignment is preserved, no user leaks between splits, every WAV header is valid, "
           "every new clip and 300 existing clips get a deep audio check, and the source snapshot is unchanged."),
        code(r'''
REPORT = RUN_DIR / "verify_merged.json"
ep("verify", "--dataset", MERGED_DIR, "--run-dir", RUN_DIR, "--source", SOURCE_DIR, "--new-dataset", NEW_OUTPUT_DIR,
   "--snapshot", ANALYSIS_DIR / "source_snapshot.json",
   "--expect-emotions", ",".join(ANALYSIS["emotions"]["labels"] + NEW_EMOTIONS), "--report", REPORT,
   "--deep-audio", "new", "--sample-existing", "300", log_file=LOG_DIR / "verify.log")
rep = json.loads(REPORT.read_text())
log(f"merged dataset OK={rep['ok']}: grid {rep['grid']}, splits {rep['splits']}, source unchanged={rep.get('source_unchanged')}")
mark_done("verified", ok=rep["ok"])
for sid in [f"{NEW_EMOTIONS[0]}_{NEW_EMOTIONS[0]}_000", f"{NEW_EMOTIONS[1]}_{NEW_EMOTIONS[1]}_000",
            f"happy_{NEW_EMOTIONS[0]}_000", "happy_happy_000"]:
    show_clip(MERGED_DIR, sid)
'''),
        md("## 16. Optional: upload to Hugging Face\n\nUploads `MERGED_DIR` only when `UPLOAD_TO_HF = True` **and** you type "
           "`UPLOAD`. If `HF_REPO_ID` is the repo that already holds the four-emotion data, files already on the Hub are "
           "skipped. In practice that means the new shards plus the rebuilt metadata files."),
        code(UPLOAD_TEMPLATE.format(upload_dir="MERGED_DIR")),
        md("## Utilities"),
        code(UTILITIES),
    ]
    return notebook(c)


def main() -> None:
    for name, nb in (("emotionplex_runpod_full_pipeline.ipynb", build_nb1()),
                     ("emotionplex_extend_six_emotions.ipynb", build_nb2())):
        path = ROOT / name
        path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"wrote {path} ({len(nb['cells'])} cells)")


if __name__ == "__main__":
    main()
