#!/usr/bin/env python3
"""One generation worker (one GPU slot) for the EmotionPlex RunPod pipeline.

Stages
  text   Qwen writes user lines / agent replies (original generate_user_line /
         generate_agent_reply, same seeds). Checkpointed per user.
  tts    Higgs TTS renders turns and packs stereo clips with the original
         ensure_user_wav / synthesize_agent_wav / compose_duplex_stereo /
         build_sidecar, in the same order as the original main() loop.
  align  MMS word alignment + export into the Hugging Face layout.

Work is split by a stable hash of user_id, so all agent emotions of a user
(and its cached user take) stay on one worker. A unit is complete only when
its last file is in place, and every file is written atomically, so a killed
worker never leaves a half-written file that a resume would trust.

Launched by ep_orchestrator.py. Reads <run_dir>/run_config.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from dataclasses import asdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ep_runtime as rt  # noqa: E402

EXIT_OOM = 75


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--stage", choices=("text", "tts", "align"), required=True)
    p.add_argument("--run-dir", type=Path, required=True)
    p.add_argument("--worker-id", type=int, required=True)
    p.add_argument("--num-workers", type=int, required=True)
    p.add_argument("--only-ids", type=Path, default=None,
                   help="Optional JSON list of unit ids to restrict this worker to (pilot runs)")
    return p.parse_args()


class Worker:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.run_dir: Path = args.run_dir.resolve()
        self.cfg: dict = json.loads((self.run_dir / "run_config.json").read_text())
        self.k = int(args.worker_id)
        self.n = int(args.num_workers)
        self.stage = args.stage
        self.tag = f"{self.stage}_worker_{self.k:02d}"
        self.log = rt.setup_logging(self.tag, self.run_dir / "logs" / f"{self.tag}.log")
        self.status_path = self.run_dir / "status" / f"{self.tag}.json"
        self.fail_path = self.run_dir / "failures" / f"{self.tag}.jsonl"
        self.status = {
            "worker_id": self.k, "num_workers": self.n, "stage": self.stage, "pid": os.getpid(),
            "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"), "started_at": rt.now_iso(),
            "assigned": 0, "skipped_existing": 0, "done": 0, "failed": 0,
            "current": None, "last_error": None, "state": "starting",
        }
        self._t0 = time.time()
        self.only_ids = None
        if args.only_ids:
            self.only_ids = set(json.loads(Path(args.only_ids).read_text()))
        self.gds = self._import_generator()

    # -- setup ------------------------------------------------------------ #
    def _import_generator(self):
        repo_ds = Path(self.cfg["repo_dataset_dir"]).resolve()
        sys.path.insert(0, str(repo_ds))
        import generate_dataset_multi_spk as gds  # the original, unmodified generator

        extra = self.cfg.get("extra_emotions") or []
        if extra:
            import ep_emotions

            ep_emotions.install(
                gds, extra,
                tts_prefix_overrides=self.cfg.get("tts_prefix_overrides") or None,
            )
        hooks = os.environ.get("EP_TEST_HOOKS")
        if hooks:  # offline tests swap the models for stubs
            import importlib

            importlib.import_module(hooks).install(gds)
        self._install_atomic_writes(gds)
        self.log.info("generator=%s emotions=%s", gds.__file__, list(gds.EMOTIONS))
        return gds

    @staticmethod
    def _install_atomic_writes(gds) -> None:
        orig_write_wav = gds.write_wav
        np = gds.np

        def write_wav(path, wav, sr=gds.SAMPLE_RATE):
            arr = np.asarray(wav, dtype=np.float32)
            if arr.ndim == 1:
                out = arr
            elif arr.ndim == 2:
                out = arr.T
            else:
                raise ValueError(f"Expected 1D or 2D audio, got shape {arr.shape}")
            rt.atomic_write_wav(Path(path), out, sr)  # same format as sf.write default (PCM_16)

        write_wav.__wrapped__ = orig_write_wav  # type: ignore[attr-defined]
        gds.write_wav = write_wav

    def write_status(self, **kw) -> None:
        self.status.update(kw)
        el = time.time() - self._t0
        self.status["elapsed_sec"] = round(el, 1)
        self.status["rate_per_hour"] = round(3600.0 * self.status["done"] / el, 1) if el > 0 else 0.0
        self.status["updated_at"] = rt.now_iso()
        try:
            rt.atomic_write_json(self.status_path, self.status)
        except OSError as exc:  # progress reporting must never stop generation
            self.log.warning("could not write status file: %s", exc)

    def record_failure(self, unit: str, exc: BaseException) -> None:
        self.status["failed"] += 1
        self.status["last_error"] = f"{unit}: {type(exc).__name__}: {exc}"[:500]
        self.fail_path.parent.mkdir(parents=True, exist_ok=True)
        with self.fail_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({
                "time": rt.now_iso(), "stage": self.stage, "worker": self.k, "unit": unit,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc()[-4000:],
            }) + "\n")
        self.log.error("FAILED %s: %s", unit, exc)

    def mine(self, user_id: str) -> bool:
        return rt.stable_bucket(user_id, self.n) == self.k

    def device(self):
        torch = self.gds.torch
        torch.set_num_threads(max(1, int(os.environ.get("OMP_NUM_THREADS", "2"))))
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        return self.gds.pick_device(None)

    # ===================================================================== #
    # text
    # ===================================================================== #
    def run_text(self) -> int:
        gds = self.gds
        plan = rt.read_jsonl(self.run_dir / "plan" / "users_plan.jsonl", tolerant=False)
        ckpt_dir = self.run_dir / "text_ckpt"
        done: set[str] = set()
        for p in sorted(ckpt_dir.glob("*.jsonl")):
            for rec in rt.read_jsonl(p):
                done.add(rec["user"]["user_id"])
        todo = [u for u in plan if self.mine(u["user_id"])
                and (self.only_ids is None or u["user_id"] in self.only_ids)]
        self.status["assigned"] = len(todo)
        todo_new = [u for u in todo if u["user_id"] not in done]
        self.status["skipped_existing"] = len(todo) - len(todo_new)
        self.write_status(state="loading")
        self.log.info("text: assigned=%d already_done=%d todo=%d", len(todo),
                      len(todo) - len(todo_new), len(todo_new))
        if not todo_new:
            self.write_status(state="finished")
            return 0

        device = self.device()
        seed = int(self.cfg["seed"])
        model = tokenizer = None
        if any(not u.get("text") for u in todo_new) or any(u.get("res_emotions") for u in todo_new):
            # Same load as generate_dataset_texts() in the original script.
            torch = gds.torch
            self.log.info("Loading LLM %s on %s", self.cfg["llm_repo"], device)
            tokenizer = gds.AutoTokenizer.from_pretrained(self.cfg["llm_repo"])
            model = gds.AutoModelForCausalLM.from_pretrained(
                self.cfg["llm_repo"],
                torch_dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                device_map="auto" if device.type == "cuda" else None,
                trust_remote_code=True,
            )
            if device.type != "cuda":
                model = model.to(device)
            model.eval()

        app = rt.JsonlAppender(ckpt_dir / f"worker_{self.k:02d}.jsonl")
        self.write_status(state="running")
        for u in todo_new:
            uid = u["user_id"]
            curr = u["curr_emotion"]
            idx = int(u["index"])
            topic = u["topic"]
            self.write_status(current=uid)
            try:
                meta = {"user_generated": False, "user_fallback": False, "agent_fallbacks": []}
                if u.get("text"):
                    user_text = u["text"]
                else:
                    meta["user_generated"] = True
                    user_seed = seed + (int(gds.hashlib.md5(uid.encode()).hexdigest()[:8], 16) % 100_000)
                    try:
                        user_text = gds.generate_user_line(
                            model, tokenizer, curr_emotion=curr, topic=topic, seed=user_seed)
                    except Exception as exc:  # same policy as the original
                        if isinstance(exc, gds.torch.cuda.OutOfMemoryError):
                            raise
                        self.log.warning("%s user line failed: %s; using fallback", uid, exc)
                        user_text = gds._fallback_user_line(curr, topic)
                        meta["user_fallback"] = True
                user = gds.UserUtterance(user_id=uid, curr_emotion=curr, topic=topic, text=user_text)
                duplexes = []
                for res in u["res_emotions"]:
                    did = gds.duplex_id_for(curr, res, idx)
                    agent_seed = seed + (int(gds.hashlib.md5(did.encode()).hexdigest()[:8], 16) % 100_000)
                    try:
                        agent_text = gds.generate_agent_reply(
                            model, tokenizer, user_text=user_text, curr_emotion=curr,
                            res_emotion=res, seed=agent_seed)
                    except Exception as exc:
                        if isinstance(exc, gds.torch.cuda.OutOfMemoryError):
                            raise
                        self.log.warning("%s agent failed: %s; using fallback", did, exc)
                        agent_text = gds._fallback_agent_reply(curr, res, user_text)
                        meta["agent_fallbacks"].append(did)
                    duplexes.append(gds.DuplexSample(
                        id=did, user_id=uid, curr_emotion=curr, res_emotion=res,
                        user_text=user_text, agent_text=agent_text, topic=topic))
                app.append({"user": asdict(user), "duplexes": [asdict(d) for d in duplexes], "meta": meta})
                self.status["done"] += 1
                self.log.info("text done %s (%d replies) user=%r", uid, len(duplexes), user_text[:80])
            except gds.torch.cuda.OutOfMemoryError as exc:
                self.record_failure(uid, exc)
                app.close()
                self.write_status(state="oom")
                return EXIT_OOM
            except Exception as exc:
                self.record_failure(uid, exc)
            self.write_status()
        app.close()
        self.write_status(state="finished", current=None)
        return 0

    # ===================================================================== #
    # tts
    # ===================================================================== #
    def _tts_args(self) -> argparse.Namespace:
        c = self.cfg
        return argparse.Namespace(
            resume=True, seed=int(c["seed"]), temperature=float(c["temperature"]),
            top_p=float(c["top_p"]), top_k=int(c["top_k"]), max_new_tokens=int(c["max_new_tokens"]),
            best_of_two=bool(c.get("best_of_two", False)), keep_candidates=False,
            gap_sec=float(c["gap_sec"]), pad_pre_max_sec=float(c["pad_pre_max_sec"]),
            pad_post_max_sec=float(c["pad_post_max_sec"]),
            user_roomtone_dbfs=float(c["user_roomtone_dbfs"]),
            text_prompt=c["text_prompt_template"],
            voice_source="dir", bootstrap_voices=False, voice_dir=Path(c["voice_dir"]),
            voice0=None, voice1=None, voice0_text=None, voice1_text=None,
            out_dir=Path(c["work_dir"]), tts_repo=c["tts_repo"],
        )

    def _install_tts_retries(self) -> None:
        """Re-sample a turn the original scorer marks as broken (empty, silent,
        clipped, or a speaking rate outside 4-28 chars/s). Keep the best score.
        With tts_quality_retries=0 this is exactly the original behavior."""
        gds = self.gds
        retries = int(self.cfg.get("tts_quality_retries", 0))
        if retries <= 0:
            return
        orig = gds.synthesize_turn
        log = self.log

        def bad(wav, score, text) -> bool:
            if wav.size == 0 or score <= -1e5:
                return True
            n_chars = max(len(gds.re.sub(r"\s+", " ", gds.strip_tts_tags(text))), 1)
            cps = n_chars / max(wav.size / gds.SAMPLE_RATE, 1e-3)
            return cps < 4.0 or cps > 28.0

        def synthesize_turn(model, tokenizer, text, voice, **kw):
            best = orig(model, tokenizer, text, voice, **kw)
            for attempt in range(1, retries + 1):
                if not bad(best[0], best[1], text):
                    break
                kw2 = dict(kw)
                kw2["base_seed"] = int(kw["base_seed"]) + 7919 * attempt
                log.warning("re-sampling weak TTS take (attempt %d, score=%.2f, dur=%.2fs): %s",
                            attempt, best[1], best[0].size / gds.SAMPLE_RATE, text[:80])
                cand = orig(model, tokenizer, text, voice, **kw2)
                if cand[1] > best[1]:
                    best = cand
            return best

        synthesize_turn.__wrapped__ = orig  # type: ignore[attr-defined]
        gds.synthesize_turn = synthesize_turn

    def _install_reference_cache(self, model) -> None:
        """Encode each voice clip once instead of once per turn.

        generate_speech(reference_audio=...) runs the codec encoder on every
        call; passing the same codes as reference_codes is the code path the
        model itself uses after encoding, so the output is unchanged."""
        if not hasattr(model, "_encode_reference") or not hasattr(model, "generate_speech"):
            return
        orig = model.generate_speech
        # key -> (codes, reference tensor). Holding the tensor keeps id() stable.
        cache: dict[tuple[int, int], tuple] = {}
        sr_default = int(getattr(model.config, "sample_rate", 24000))

        def generate_speech(text, tokenizer, *, reference_audio=None, reference_sample_rate=None,
                            reference_codes=None, **kw):
            if reference_audio is not None and reference_codes is None:
                key = (id(reference_audio), int(reference_sample_rate or sr_default))
                if key not in cache:
                    cache[key] = (model._encode_reference(reference_audio, key[1]).cpu(), reference_audio)
                return orig(text, tokenizer, reference_codes=cache[key][0], **kw)
            return orig(text, tokenizer, reference_audio=reference_audio,
                        reference_sample_rate=reference_sample_rate,
                        reference_codes=reference_codes, **kw)

        model.generate_speech = generate_speech

    def run_tts(self) -> int:
        gds = self.gds
        np = gds.np
        work = Path(self.cfg["work_dir"])
        stereo_dir = work / "stereo_wav"
        turns_dir = work / "turns"
        stereo_dir.mkdir(parents=True, exist_ok=True)
        turns_dir.mkdir(parents=True, exist_ok=True)
        duplexes = gds.load_dialogues_jsonl(work / "dialogues.jsonl")
        users = gds.load_users_jsonl(work / "users.jsonl")
        users_by_id = {u.user_id: u for u in users}

        mine = [d for d in duplexes if self.mine(d.user_id)
                and (self.only_ids is None or d.id in self.only_ids)]
        todo = [d for d in mine
                if not ((stereo_dir / f"{d.id}.wav").exists() and (stereo_dir / f"{d.id}.json").exists())]
        self.status["assigned"] = len(mine)
        self.status["skipped_existing"] = len(mine) - len(todo)
        self.log.info("tts: assigned=%d already_done=%d todo=%d", len(mine), len(mine) - len(todo), len(todo))
        self.write_status(state="loading")
        if not todo:
            self.write_status(state="finished")
            return 0

        args = self._tts_args()
        device = self.device()
        self._install_tts_retries()
        model, tokenizer = gds.load_tts(args.tts_repo, device)
        self._install_reference_cache(model)
        voices = gds.resolve_voices(args, model, tokenizer)

        roomtone_path = Path(self.cfg["roomtone"])
        roomtone_tensor, _ = gds.load_mono(roomtone_path, gds.SAMPLE_RATE)
        roomtone_pcm = roomtone_tensor.numpy()
        if roomtone_pcm.size == 0:
            raise SystemExit(f"User roomtone WAV is empty: {roomtone_path}")
        labels = self.cfg.get("text_prompt_labels") or {}

        user_wav_cache: dict[str, tuple] = {}
        consecutive_oom = 0
        self.write_status(state="running")
        for sample in todo:
            self.write_status(current=sample.id)
            wav_path = stereo_dir / f"{sample.id}.wav"
            meta_path = stereo_dir / f"{sample.id}.json"
            t_start = time.time()
            for attempt in (1, 2):
                try:
                    user = users_by_id.get(sample.user_id) or gds.UserUtterance(
                        user_id=sample.user_id, curr_emotion=sample.curr_emotion,
                        topic=sample.topic, text=sample.user_text)
                    agent_voice, user_voice = gds.pick_voice_pair(voices, sample.user_id)
                    if sample.user_id not in user_wav_cache:
                        user_wav_cache.clear()  # one user at a time; bounded memory
                        user_wav_cache[sample.user_id] = gds.ensure_user_wav(
                            model, tokenizer, user, user_voice, turns_dir, args, None)
                    user_wav, user_path = user_wav_cache[sample.user_id]
                    agent_wav, agent_path = gds.synthesize_agent_wav(
                        model, tokenizer, sample, agent_voice, turns_dir, args, None)
                    stereo, user_dur, agent_start, agent_dur, pad_pre_sec, pad_post_sec = (
                        gds.compose_duplex_stereo(
                            user_wav, agent_wav, gap_sec=args.gap_sec, roomtone=roomtone_pcm,
                            rng=gds._rng_for_sample(args.seed, sample.id),
                            pad_pre_max_sec=args.pad_pre_max_sec,
                            pad_post_max_sec=args.pad_post_max_sec,
                            roomtone_dbfs=args.user_roomtone_dbfs,
                        )
                    )
                    peak = float(np.max(np.abs(stereo))) if stereo.size else 0.0
                    if peak > 1e-6:
                        stereo = (0.95 * stereo / peak).astype(np.float32)
                    gds.write_wav(wav_path, stereo, gds.SAMPLE_RATE)
                    label = labels.get(sample.res_emotion, sample.res_emotion)
                    meta = gds.build_sidecar(
                        sample, wav_path=wav_path, user_path=user_path, agent_path=agent_path,
                        user_dur=user_dur, agent_start=agent_start, agent_dur=agent_dur,
                        gap_sec=args.gap_sec, pad_pre_sec=pad_pre_sec, pad_post_sec=pad_post_sec,
                        text_prompt=gds.format_text_prompt(args.text_prompt, label),
                        agent_voice=agent_voice, user_voice=user_voice,
                        roomtone_path=roomtone_path, roomtone_dbfs=args.user_roomtone_dbfs,
                    )
                    rt.atomic_write_text(meta_path, json.dumps(meta, indent=2) + "\n")
                    self.status["done"] += 1
                    consecutive_oom = 0
                    self.log.info("completed %s (%.2fs audio, %.1fs wall) -> %s",
                                  sample.id, float(meta["duration"]), time.time() - t_start, wav_path)
                    break
                except gds.torch.cuda.OutOfMemoryError as exc:
                    user_wav_cache.clear()
                    gds.free_memory()
                    consecutive_oom += 1
                    if attempt == 2:
                        self.record_failure(sample.id, exc)
                    if consecutive_oom >= 3:
                        self.write_status(state="oom")
                        return EXIT_OOM
                except Exception as exc:
                    user_wav_cache.pop(sample.user_id, None)
                    self.record_failure(sample.id, exc)
                    break
            self.write_status()
        self.write_status(state="finished", current=None)
        return 0

    # ===================================================================== #
    # align + export
    # ===================================================================== #
    def run_align(self) -> int:
        gds = self.gds
        import ep_mms_align

        layout = json.loads((self.run_dir / "layout.json").read_text())
        out_dir = Path(layout["output_dir"])
        work = Path(self.cfg["work_dir"])
        link_mode = layout.get("link_mode", "hardlink")
        samples: dict[str, dict] = layout["samples"]
        turns_map: dict[str, dict] = layout["turns"]
        voice_rel: dict[str, str] = layout["voice_rel"]
        roomtone_rel: str = layout["roomtone_rel"]
        order = layout.get("order") or sorted(samples)

        mine = [sid for sid in order if self.mine(samples[sid]["user_id"])
                and (self.only_ids is None or sid in self.only_ids)]
        todo = [sid for sid in mine if not (out_dir / samples[sid]["json"]).exists()]
        self.status["assigned"] = len(mine)
        self.status["skipped_existing"] = len(mine) - len(todo)
        self.log.info("align: assigned=%d already_done=%d todo=%d", len(mine), len(mine) - len(todo), len(todo))
        if not todo:
            self.write_status(state="finished")
            return 0
        self.write_status(state="loading")
        device = self.device()
        aligner = ep_mms_align.MMSAligner(device)
        self.write_status(state="running")
        align_cache: dict = {}  # user takes are shared by all agent emotions of a user

        for sid in todo:
            self.write_status(current=sid)
            try:
                entry = samples[sid]
                meta = json.loads((work / "stereo_wav" / f"{sid}.json").read_text())
                wavs = {}
                for turn in meta["turns"]:
                    name = Path(turn["path"]).name
                    audio, _ = gds.load_mono(work / "turns" / name, gds.SAMPLE_RATE)
                    wavs[int(turn["index"])] = audio.numpy()
                aligned = ep_mms_align.align_sidecar(meta, wavs, aligner, gds, cache=align_cache)

                stereo_rel = entry["wav"]
                stereo_dir_rel = os.path.dirname(stereo_rel)
                for turn in aligned["turns"]:
                    name = Path(turn["path"]).name
                    t = turns_map[name]
                    if t.get("place"):
                        rt.place_file(work / "turns" / name, out_dir / t["rel"], link_mode)
                    turn["path"] = t["rel"]
                rt.place_file(work / "stereo_wav" / f"{sid}.wav", out_dir / stereo_rel, link_mode)

                def vrel(name):
                    return os.path.relpath(voice_rel[str(name)], stereo_dir_rel).replace(os.sep, "/")

                aligned["user_roomtone"] = roomtone_rel
                agent_name = aligned["voices"]["agent"]["name"]
                user_name = aligned["voices"]["user"]["name"]
                aligned["voice_prompt"] = vrel(agent_name)
                aligned["voices"]["agent"]["path"] = vrel(agent_name)
                aligned["voices"]["user"]["path"] = vrel(user_name)
                aligned["wav"] = stereo_rel
                rt.atomic_write_text(out_dir / entry["json"], json.dumps(aligned, indent=2) + "\n")
                self.status["done"] += 1
                self.log.info("exported %s aligner=%s -> %s", sid, aligned["aligner"], out_dir / stereo_rel)
            except Exception as exc:
                self.record_failure(sid, exc)
            self.write_status()
        self.write_status(state="finished", current=None)
        return 0

    def run(self) -> int:
        try:
            return {"text": self.run_text, "tts": self.run_tts, "align": self.run_align}[self.stage]()
        except SystemExit:
            raise
        except BaseException as exc:
            self.log.error("worker crashed: %s\n%s", exc, traceback.format_exc())
            self.write_status(state="crashed", last_error=f"{type(exc).__name__}: {exc}"[:500])
            if "OutOfMemoryError" in type(exc).__name__:
                return EXIT_OOM
            return 1


def main() -> None:
    args = parse_args()
    sys.exit(Worker(args).run())


if __name__ == "__main__":
    main()
