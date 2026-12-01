#!/usr/bin/env python3
"""Dataset tooling for the EmotionPlex RunPod notebooks.

Subcommands (run with the pipeline venv's python):

  analyze-source    Inspect an existing EmotionPlex dataset folder (read-only):
                    layout, shards, metadata, sidecars, splits, audio headers,
                    voice pool order, generator parameters; snapshot for
                    integrity checks.
  prepare-voices    Install voice clips + room tone where the original
                    generator expects them (voice_prompts/libritts_r/,
                    assets/roomtone/classroom.wav).
  plan-original     Plan a fresh 4-emotion run (notebook 1).
  plan-extend       Plan only the missing rows for extra emotions (notebook 2).
  consolidate-text  Merge text checkpoints into users.jsonl / dialogues.jsonl.
  layout            Assign Hugging Face shard paths to every new file.
  finalize          Write dataset-level files (manifests, splits, README, ...).
  merge             Build the merged dataset (source + new), source untouched.
  verify            Structural, metadata and audio verification report.
  check-snapshot    Confirm the source folder is unchanged.
  upload            Upload a dataset folder to the Hugging Face Hub.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import ep_runtime as rt  # noqa: E402

METADATA_FILES = (
    "README.md", "users.jsonl", "dialogues.jsonl", "train.jsonl", "val.jsonl",
    "split_manifest.json", "manifest_by_mapping.json", "preview.jsonl",
)
SKIP_DIRS = {".cache", ".git", ".ipynb_checkpoints", "__pycache__"}
SHARD_RE = re.compile(r"^\d{3,}$")
ID_RE = re.compile(r"^([a-z]+)_([a-z]+)_(\d+)$")
PREVIEW_PAIRS_ORIGINAL = (
    "angry_angry", "angry_happy", "happy_sad", "sad_sad",
    "sad_neutral", "neutral_neutral", "happy_happy", "neutral_angry",
)


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def load_gds(repo_dataset_dir: Path, extra: list[str] | None = None, tts_prefix_overrides=None):
    sys.path.insert(0, str(Path(repo_dataset_dir).resolve()))
    import generate_dataset_multi_spk as gds

    if extra:
        import ep_emotions

        if getattr(gds, "_EP_EXTRA_EMOTIONS", None) is None:
            ep_emotions.install(gds, extra, tts_prefix_overrides=tts_prefix_overrides)
    return gds


def parse_id(sid: str):
    m = ID_RE.match(sid)
    if not m:
        return None
    return m.group(1), m.group(2), int(m.group(3))


def threads_map(fn, items, threads: int = 32):
    with ThreadPoolExecutor(max_workers=threads) as ex:
        return list(ex.map(fn, items))


def read_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_lines(path: Path) -> list[str]:
    if not Path(path).exists():
        return []
    return [ln for ln in Path(path).read_text(encoding="utf-8").split("\n") if ln.strip()]


def walk_files(root: Path):
    root = Path(root)
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
        for fn in filenames:
            p = Path(dirpath) / fn
            yield p.relative_to(root).as_posix(), p


def fmt_hm(sec: float, mode: str = "floor") -> str:
    minutes = sec / 60.0
    total_m = int(math.floor(minutes)) if mode == "floor" else int(round(minutes))
    return f"{total_m // 60}h{total_m % 60:02d}m"


def emotion_order(found: set[str], base=("happy", "sad", "angry", "neutral")) -> list[str]:
    out = [e for e in base if e in found]
    out += sorted(e for e in found if e not in base)
    return out


# ---------------------------------------------------------------------------
# Source index
# ---------------------------------------------------------------------------


class DatasetIndex:
    """File index of an EmotionPlex dataset folder (sharded or flat)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.stereo_wav: dict[str, str] = {}
        self.stereo_json: dict[str, str] = {}
        self.turns: dict[str, str] = {}
        self.other: list[str] = []
        self.stereo_shards: dict[str, int] = collections.Counter()
        self.turn_shards: dict[str, int] = collections.Counter()
        self.layout = "unknown"
        for rel, _ in walk_files(self.root):
            parts = rel.split("/")
            if parts[0] == "stereo_wav":
                name = parts[-1]
                stem, ext = os.path.splitext(name)
                if len(parts) == 3:
                    self.stereo_shards[parts[1]] += 1
                if ext == ".wav":
                    self.stereo_wav[stem] = rel
                elif ext == ".json":
                    self.stereo_json[stem] = rel
                else:
                    self.other.append(rel)
            elif parts[0] == "turns":
                if len(parts) == 3:
                    self.turn_shards[parts[1]] += 1
                self.turns[parts[-1]] = rel
            else:
                self.other.append(rel)
        sharded = any(SHARD_RE.match(s) for s in self.stereo_shards)
        flat = any(rel.count("/") == 1 for rel in self.stereo_wav.values())
        self.layout = "sharded" if sharded and not flat else ("flat" if flat and not sharded else
                                                               ("mixed" if sharded and flat else "empty"))

    def max_shard(self, which: str) -> int:
        shards = self.stereo_shards if which == "stereo" else self.turn_shards
        nums = [int(s) for s in shards if SHARD_RE.match(s)]
        return max(nums) if nums else -1

    def shard_width(self) -> int:
        names = [s for s in list(self.stereo_shards) + list(self.turn_shards) if SHARD_RE.match(s)]
        return max((len(s) for s in names), default=3)

    def per_shard(self, which: str) -> int:
        shards = self.stereo_shards if which == "stereo" else self.turn_shards
        counts = [c for s, c in shards.items() if SHARD_RE.match(s)]
        if not counts:
            return 0
        top = max(counts)
        return top // 2 if which == "stereo" else top


# ---------------------------------------------------------------------------
# analyze-source
# ---------------------------------------------------------------------------


def infer_template(sidecars: list[dict]) -> tuple[str | None, float]:
    votes = collections.Counter()
    for m in sidecars:
        tp = m.get("text_prompt")
        res = (m.get("styletalk") or {}).get("res_emotion")
        if not tp or not res or res not in tp:
            continue
        votes[tp.replace(res, "{emotion}", 1)] += 1
    if not votes:
        return None, 0.0
    tmpl, n = votes.most_common(1)[0]
    return tmpl, n / max(1, len(sidecars))


def speech_stats(sidecars: list[dict]) -> dict:
    user = collections.Counter()
    agent = collections.Counter()
    for m in sidecars:
        st = m.get("styletalk") or {}
        for t in m.get("turns", []):
            d = float(t["end"]) - float(t["start"])
            if t.get("role") == "user":
                user[st.get("curr_emotion")] += d
            elif t.get("role") == "agent":
                agent[st.get("res_emotion")] += d
    return {"user_sec": dict(user), "agent_sec": dict(agent),
            "total_sec": float(sum(user.values()) + sum(agent.values()))}


def parse_readme_table(readme: str) -> dict:
    """{'User': {'Happy': '7h53m', ...}, 'Agent': {...}, 'total': '55h23m'}"""
    out: dict = {}
    lines = readme.splitlines()
    header = None
    for ln in lines:
        if ln.startswith("| |") or ln.startswith("|  |"):
            header = [c.strip() for c in ln.strip("|").split("|")][1:]
        elif header and ln.startswith("|") and not set(ln) <= set("|-: "):
            cells = [c.strip() for c in ln.strip("|").split("|")]
            if cells[0] in ("User", "Agent"):
                out[cells[0]] = dict(zip(header, cells[1:]))
    m = re.search(r"Total speech time is (\d+h\d+m)", readme)
    if m:
        out["total"] = m.group(1)
    return out


def cmd_analyze_source(a) -> int:
    src = Path(a.source).resolve()
    out_dir = Path(a.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    log = rt.setup_logging("analyze", out_dir / "analyze_source.log")
    if not src.exists():
        log.error("Source dataset not found: %s", src)
        return 2
    gds = load_gds(Path(a.repo_dataset_dir))
    errors: list[str] = []
    warnings: list[str] = []
    A: dict = {"source": str(src), "generated_at": rt.now_iso()}

    # 1) file tree ---------------------------------------------------------
    log.info("Indexing %s ...", src)
    idx = DatasetIndex(src)
    top = collections.Counter(rel.split("/")[0] for rel, _ in walk_files(src))
    A["tree"] = {
        "top_level_counts": dict(top),
        "layout": idx.layout,
        "stereo_wav": len(idx.stereo_wav), "stereo_json": len(idx.stereo_json), "turns": len(idx.turns),
        "stereo_shards": dict(sorted(idx.stereo_shards.items())),
        "turn_shards": dict(sorted(idx.turn_shards.items())),
        "stereo_per_shard": idx.per_shard("stereo"), "turns_per_shard": idx.per_shard("turns"),
        "max_stereo_shard": idx.max_shard("stereo"), "max_turn_shard": idx.max_shard("turns"),
        "shard_width": idx.shard_width(),
        "has_hf_cache_dir": (src / ".cache").exists(),
    }
    log.info("layout=%s stereo_wav=%d stereo_json=%d turns=%d shards=%s", idx.layout,
             len(idx.stereo_wav), len(idx.stereo_json), len(idx.turns), dict(sorted(idx.stereo_shards.items())))
    if idx.layout in ("empty", "mixed", "unknown"):
        errors.append(f"Unexpected stereo_wav layout: {idx.layout}")
    only_wav = sorted(set(idx.stereo_wav) - set(idx.stereo_json))
    only_json = sorted(set(idx.stereo_json) - set(idx.stereo_wav))
    if only_wav or only_json:
        errors.append(f"Unpaired stereo files: {len(only_wav)} wav-only, {len(only_json)} json-only")
    for shard, c in list(idx.stereo_shards.items()) + list(idx.turn_shards.items()):
        if c > 10000:
            warnings.append(f"shard {shard} has {c} files (> Hub limit 10000)")

    # 2) metadata files ----------------------------------------------------
    present = {f: (src / f).exists() for f in METADATA_FILES + ("NOTICE", ".gitattributes")}
    A["metadata_files"] = present
    users_rows = [json.loads(x) for x in read_lines(src / "users.jsonl")]
    dlg_rows = [json.loads(x) for x in read_lines(src / "dialogues.jsonl")]
    train_rows = [json.loads(x) for x in read_lines(src / "train.jsonl")]
    val_rows = [json.loads(x) for x in read_lines(src / "val.jsonl")]
    split_manifest = read_json(src / "split_manifest.json") if present["split_manifest.json"] else None
    readme = (src / "README.md").read_text(encoding="utf-8") if present["README.md"] else ""

    # 3) sidecars ------------------------------------------------------------
    ids_sorted = sorted(idx.stereo_json)
    log.info("Reading %d sidecars ...", len(ids_sorted))
    sidecars = threads_map(lambda sid: read_json(src / idx.stereo_json[sid]), ids_sorted, a.threads)
    by_id = dict(zip(ids_sorted, sidecars))
    keysets = collections.Counter(tuple(m.keys()) for m in sidecars)
    path_style = collections.Counter()
    aligners = collections.Counter(m.get("aligner") for m in sidecars)
    field_vals = collections.defaultdict(collections.Counter)
    id_mismatch = 0
    for sid, m in by_id.items():
        wav = str(m.get("wav", ""))
        path_style["dataset_relative" if wav.startswith("stereo_wav/") else
                    ("absolute" if wav.startswith("/") else "legacy_prefixed")] += 1
        for k in ("sample_rate", "gap_sec", "user_roomtone_dbfs", "user_roomtone"):
            field_vals[k][json.dumps(m.get(k))] += 1
        field_vals["channel_layout"][json.dumps(m.get("channel_layout"), sort_keys=True)] += 1
        field_vals["voice_prompt_prefix"][str(m.get("voice_prompt", ""))[:6]] += 1
        if m.get("id") != sid:
            id_mismatch += 1
    if id_mismatch:
        errors.append(f"{id_mismatch} sidecars whose 'id' differs from the file name")
    A["sidecars"] = {
        "count": len(sidecars),
        "key_orders": [{"keys": list(k), "count": c} for k, c in keysets.most_common()],
        "path_style": dict(path_style),
        "aligner": dict(aligners),
        "field_values": {k: dict(v) for k, v in field_vals.items()},
    }
    if path_style.get("legacy_prefixed"):
        warnings.append(
            f"{path_style['legacy_prefixed']} sidecars keep pre-upload paths in 'wav'/'turns[].path' "
            "(e.g. 'dataset_v4_55h/...'); the trainer only reads 'voice_prompt' (relative), "
            "'alignments' and 'text_prompt', so these are informational. Kept byte-identical by default."
        )

    # 4) emotions / mappings / users ----------------------------------------
    if not dlg_rows:
        warnings.append("dialogues.jsonl missing: reconstructing dialogue rows from sidecars")
        for sid in ids_sorted:
            m = by_id[sid]
            st = m["styletalk"]
            dlg_rows.append({"id": sid, "user_id": m["user_id"], "curr_emotion": st["curr_emotion"],
                             "res_emotion": st["res_emotion"], "user_text": m["turns"][0]["text"],
                             "agent_text": m["turns"][1]["text"], "topic": st.get("topic", "")})
    if not users_rows:
        warnings.append("users.jsonl missing: reconstructing users from dialogues")
        seen = {}
        for d in dlg_rows:
            seen.setdefault(d["user_id"], {"user_id": d["user_id"], "curr_emotion": d["curr_emotion"],
                                           "topic": d.get("topic", ""), "text": d["user_text"]})
        users_rows = list(seen.values())
    curr_set = {d["curr_emotion"] for d in dlg_rows}
    res_set = {d["res_emotion"] for d in dlg_rows}
    emotions = emotion_order(curr_set | res_set)
    mapping_idx = collections.defaultdict(set)
    for d in dlg_rows:
        mapping_idx[(d["curr_emotion"], d["res_emotion"])].add(int(d["id"].rsplit("_", 1)[1]))
    counts = {f"{c}->{r}": len(v) for (c, r), v in sorted(mapping_idx.items())}
    n_per = sorted({len(v) for v in mapping_idx.values()})
    N = n_per[0] if n_per else 0
    complete_grid = all((c, r) in mapping_idx for c in emotions for r in emotions)
    contiguous = all(v == set(range(len(v))) for v in mapping_idx.values())
    if len(n_per) != 1:
        errors.append(f"Unbalanced mappings: per-mapping counts {n_per}")
    if not complete_grid:
        errors.append("Emotion grid is not complete (some curr->res mappings missing)")
    if not contiguous:
        errors.append("Sample indices are not contiguous 0..N-1 in every mapping")
    missing_audio = [d["id"] for d in dlg_rows if d["id"] not in idx.stereo_wav]
    if missing_audio:
        errors.append(f"{len(missing_audio)} dialogue rows without stereo audio (e.g. {missing_audio[:3]})")
    users_by_emotion = collections.Counter(u["curr_emotion"] for u in users_rows)
    user_text = {u["user_id"]: u["text"] for u in users_rows}
    txt_mismatch = sum(1 for d in dlg_rows if user_text.get(d["user_id"]) != d["user_text"])
    missing_user_turns = [u["user_id"] for u in users_rows if f"{u['user_id']}.wav" not in idx.turns]
    if missing_user_turns:
        errors.append(f"{len(missing_user_turns)} user turn WAVs missing from turns/ "
                      "(needed to reuse the existing user audio for new agent emotions)")
    A["emotions"] = {
        "labels": emotions, "curr": emotion_order(curr_set), "res": emotion_order(res_set),
        "samples_per_mapping": N, "mapping_counts": counts, "complete_grid": complete_grid,
        "contiguous_indices": contiguous, "users": len(users_rows),
        "users_by_emotion": dict(users_by_emotion), "dialogues": len(dlg_rows),
        "user_text_mismatches": txt_mismatch,
        "user_turns_missing": len(missing_user_turns),
    }
    log.info("emotions=%s N=%d mappings=%d users=%d dialogues=%d", emotions, N, len(mapping_idx),
             len(users_rows), len(dlg_rows))

    # 5) generator parameters reproduced from the data --------------------
    gds_seed = int(split_manifest.get("seed", 42)) if split_manifest else 42
    pad_ok = 0
    timing_ok = 0
    gap = None
    for sid, m in by_id.items():
        rng = gds._rng_for_sample(gds_seed, sid)
        pre = int(round(rng.uniform(0.0, 1.0) * gds.SAMPLE_RATE)) / float(gds.SAMPLE_RATE)
        post = int(round(rng.uniform(0.0, 1.0) * gds.SAMPLE_RATE)) / float(gds.SAMPLE_RATE)
        pad_ok += abs(pre - float(m["pad_pre_sec"])) < 1e-9 and abs(post - float(m["pad_post_sec"])) < 1e-9
        gap = float(m.get("gap_sec", 0.2))
        t0, t1 = m["turns"][0], m["turns"][1]
        timing_ok += (abs(float(t1["start"]) - (float(t0["end"]) + gap)) < 1e-6
                      and abs(float(t1["end"]) + float(m["pad_post_sec"]) - float(m["duration"])) < 1e-6)
    tmpl, tmpl_frac = infer_template(sidecars)
    A["generator"] = {
        "seed": gds_seed, "seed_pad_match": f"{pad_ok}/{len(by_id)}",
        "pad_max_sec": [gds.PAD_PRE_MAX_SEC, gds.PAD_POST_MAX_SEC],
        "timeline_match": f"{timing_ok}/{len(by_id)}", "gap_sec": gap,
        "text_prompt_template": tmpl, "template_coverage": round(tmpl_frac, 4),
        "user_roomtone_dbfs": next(iter(field_vals["user_roomtone_dbfs"]), None),
    }
    if by_id and pad_ok != len(by_id):
        warnings.append(f"Only {pad_ok}/{len(by_id)} sidecars reproduce pad lengths with seed={gds_seed} "
                        "and the default 1.0 s pad maxima")
    if by_id and timing_ok != len(by_id):
        warnings.append(f"Only {timing_ok}/{len(by_id)} sidecars match the [pre][user][gap][agent][post] timeline")

    # tagged text reproduction (informational) --
    tag_agent = sum(1 for m in sidecars if gds.wrap_emotion_tag(
        m["styletalk"]["res_emotion"], m["turns"][1]["text"], seed_key=f"{m['id']}:agent")
        == (m.get("tagged_text") or {}).get("agent"))
    tag_user = sum(1 for m in sidecars if gds.wrap_emotion_tag(
        m["styletalk"]["curr_emotion"], m["turns"][0]["text"], seed_key=f"{m['user_id']}:user")
        == (m.get("tagged_text") or {}).get("user"))
    A["generator"]["tagged_text_match"] = {"agent": f"{tag_agent}/{len(sidecars)}", "user": f"{tag_user}/{len(sidecars)}"}

    # 6) voice pool ----------------------------------------------------------
    vm_path = src / "voice_prompts" / "manifest.json"
    voice_info: dict = {"manifest": vm_path.exists()}
    if vm_path.exists():
        vm = read_json(vm_path)
        rows = vm.get("clips") or vm.get("speakers") or []
        voice_info.update({"format": "clips" if "clips" in vm else "speakers", "n": len(rows),
                           "genders": dict(collections.Counter(r.get("gender") for r in rows))})
        orders = {
            "numeric": sorted(rows, key=lambda r: (int(r["id"]) if str(r["id"]).isdigit() else 10**12, str(r["id"]))),
            "manifest": list(rows),
            "lexicographic": sorted(rows, key=lambda r: str(r["id"])),
        }
        torch = gds.torch
        dummy = torch.zeros(1)
        users_seen = {}
        for m in sidecars:
            users_seen.setdefault(m["user_id"], (m["voices"]["agent"]["name"], m["voices"]["user"]["name"]))
        scores = {}
        for name, ordered in orders.items():
            pool = [gds.VoiceRef(audio=dummy, sample_rate=24000, text=None, path=None,
                                 name=str(r["id"]), gender=str(r.get("gender") or "").upper()) for r in ordered]
            ok = 0
            for uid, (agent_name, user_name) in users_seen.items():
                av, uv = gds.pick_voice_pair(pool, uid)
                ok += (av.name == str(agent_name) and uv.name == str(user_name))
            scores[name] = ok
        best = max(scores, key=lambda k: scores[k]) if scores else None
        voice_info.update({"order_match": {k: f"{v}/{len(users_seen)}" for k, v in scores.items()},
                           "best_order": best, "users_checked": len(users_seen)})
        if users_seen and scores.get(best, 0) != len(users_seen):
            errors.append(f"No voice-pool order reproduces every user's voice pair ({voice_info['order_match']}); "
                          "new agent turns would not keep the existing voices")
        missing_wavs = [r["id"] for r in rows if not (src / r["wav"]).exists()
                        and not (vm_path.parent / Path(r["wav"]).name).exists()]
        if missing_wavs:
            errors.append(f"{len(missing_wavs)} voice clips listed in the manifest are missing")
    else:
        errors.append("voice_prompts/manifest.json not found in the source dataset")
    A["voices"] = voice_info
    room = src / "roomtone" / "classroom.wav"
    A["roomtone"] = {"path": "roomtone/classroom.wav", "exists": room.exists()}
    if not room.exists():
        errors.append("roomtone/classroom.wav not found in the source dataset")

    # 7) splits ----------------------------------------------------------------
    split_info: dict = {"train": len(train_rows), "val": len(val_rows), "split_manifest": bool(split_manifest)}
    if split_manifest:
        rows = []
        dur_by_path = {r["path"]: r["duration"] for r in train_rows + val_rows}
        for d in dlg_rows:
            rel = idx.stereo_wav.get(d["id"])
            rows.append({"id": d["id"], "curr_emotion": d["curr_emotion"], "res_emotion": d["res_emotion"],
                         "path": rel, "duration": dur_by_path.get(rel, 0.0)})
        tr, va, info = gds.balanced_emotion_split(rows, val_fraction=float(split_manifest["val_fraction"]),
                                                  seed=int(split_manifest["seed"]))
        split_info.update({
            "val_fraction": split_manifest["val_fraction"], "seed": split_manifest["seed"],
            "val_indices_reproduced": info["val_indices"] == split_manifest["val_indices"],
            "train_set_reproduced": {r["path"] for r in tr} == {r["path"] for r in train_rows},
            "val_set_reproduced": {r["path"] for r in va} == {r["path"] for r in val_rows},
            "train_order_reproduced": [r["path"] for r in tr] == [r["path"] for r in train_rows],
            "durations_match_sidecars": all(
                abs(float(by_id[d["id"]]["duration"]) - float(dur_by_path.get(idx.stereo_wav[d["id"]], -1))) < 1e-9
                for d in dlg_rows if d["id"] in by_id),
            "path_format": (train_rows[0]["path"] if train_rows else None),
        })
        for k in ("val_indices_reproduced", "train_set_reproduced", "val_set_reproduced"):
            if not split_info[k]:
                errors.append(f"split check failed: {k}")
    else:
        warnings.append("split_manifest.json missing: val fraction 0.05 / seed 42 assumed")
    A["splits"] = split_info

    # 8) speech time vs README --------------------------------------------
    ss = speech_stats(sidecars)
    table = parse_readme_table(readme) if readme else {}
    rounding = None
    if table.get("User"):
        for mode in ("floor", "round"):
            ok = all(table["User"].get(e.capitalize()) == fmt_hm(ss["user_sec"].get(e, 0), mode) and
                     table["Agent"].get(e.capitalize()) == fmt_hm(ss["agent_sec"].get(e, 0), mode)
                     for e in emotions)
            if ok:
                rounding = mode
                break
    A["speech_time"] = {"computed": {k: (v if k == "total_sec" else {e: fmt_hm(s) for e, s in v.items()})
                                     for k, v in ss.items()},
                        "readme_table": table, "rounding_mode": rounding or "floor",
                        "readme_reproduced": rounding is not None}

    # 9) audio headers -------------------------------------------------------
    if a.audio_scan != "none":
        import soundfile as sf

        def info(rel):
            try:
                i = sf.info(str(src / rel))
                return rel, i.samplerate, i.channels, i.subtype, i.frames
            except Exception as exc:
                return rel, None, None, f"ERROR {exc}", 0
        stereo_rels = sorted(idx.stereo_wav.values())
        turn_rels = sorted(idx.turns.values())
        log.info("Scanning %d stereo + %d turn WAV headers ...", len(stereo_rels), len(turn_rels))
        s_info = threads_map(info, stereo_rels, a.threads)
        t_info = threads_map(info, turn_rels, a.threads)
        s_fmt = collections.Counter((sr, ch, st) for _, sr, ch, st, _ in s_info)
        t_fmt = collections.Counter((sr, ch, st) for _, sr, ch, st, _ in t_info)
        dur_err = 0
        stem_to_frames = {Path(rel).stem: fr for rel, _, _, _, fr in s_info}
        for sid, m in by_id.items():
            fr = stem_to_frames.get(sid, 0)
            if abs(fr / 24000.0 - float(m["duration"])) > 2.0 / 24000:
                dur_err += 1
        durs = sorted(fr / 24000.0 for *_, fr in s_info)
        A["audio"] = {
            "stereo_formats": {f"{k[0]}Hz/{k[1]}ch/{k[2]}": v for k, v in s_fmt.items()},
            "turn_formats": {f"{k[0]}Hz/{k[1]}ch/{k[2]}": v for k, v in t_fmt.items()},
            "stereo_duration_sec": {"min": durs[0] if durs else None, "median": durs[len(durs) // 2] if durs else None,
                                    "max": durs[-1] if durs else None, "total_hours": sum(durs) / 3600.0},
            "sidecar_duration_mismatches": dur_err,
        }
        if set(s_fmt) - {(24000, 2, "PCM_16")}:
            errors.append(f"Unexpected stereo formats: {A['audio']['stereo_formats']}")
        if set(t_fmt) - {(24000, 1, "PCM_16")}:
            errors.append(f"Unexpected turn formats: {A['audio']['turn_formats']}")
        if dur_err:
            errors.append(f"{dur_err} stereo WAVs whose length differs from sidecar 'duration'")

    # 10) snapshot -------------------------------------------------------------
    snap = []
    for rel, p in walk_files(src):
        st = p.stat()
        snap.append([rel, st.st_size, st.st_mtime_ns])
    rt.atomic_write_json(out_dir / "source_snapshot.json", {"root": str(src), "files": snap}, indent=None)
    A["snapshot"] = {"files": len(snap), "bytes": sum(s[1] for s in snap)}

    A["errors"] = errors
    A["warnings"] = warnings
    rt.atomic_write_json(out_dir / "analysis.json", A)
    rt.atomic_write_text(out_dir / "analysis_report.md", render_analysis_report(A))
    print(render_analysis_report(A))
    if errors:
        log.error("%d blocking problems found", len(errors))
        return 1
    log.info("Source analysis OK -> %s", out_dir / "analysis.json")
    return 0


def render_analysis_report(A: dict) -> str:
    t, e, g = A.get("tree", {}), A.get("emotions", {}), A.get("generator", {})
    s, sp, v = A.get("sidecars", {}), A.get("splits", {}), A.get("voices", {})
    lines = [
        "# Source dataset analysis", "",
        f"- Source: `{A.get('source')}`",
        f"- Layout: **{t.get('layout')}**; stereo WAV={t.get('stereo_wav')} JSON={t.get('stereo_json')} turns={t.get('turns')}",
        f"- Stereo shards: {t.get('stereo_shards')} (≤{t.get('stereo_per_shard')} clips/shard)",
        f"- Turn shards: {t.get('turn_shards')} (≤{t.get('turns_per_shard')} files/shard)",
        f"- Emotions: {e.get('labels')}; samples per mapping N={e.get('samples_per_mapping')}; "
        f"complete grid={e.get('complete_grid')}; contiguous indices={e.get('contiguous_indices')}",
        f"- Users: {e.get('users')} {e.get('users_by_emotion')}; dialogues: {e.get('dialogues')}",
        f"- Generator: seed={g.get('seed')} (pads reproduced {g.get('seed_pad_match')}), gap={g.get('gap_sec')} s, "
        f"timeline {g.get('timeline_match')}, text_prompt template `{g.get('text_prompt_template')}`",
        f"- Tagged text reproduced: {g.get('tagged_text_match')}",
        f"- Sidecar path styles: {s.get('path_style')}; aligner: {s.get('aligner')}",
        f"- Voices: {v.get('n')} clips {v.get('genders')}; order check {v.get('order_match')} -> **{v.get('best_order')}**",
        f"- Splits: train={sp.get('train')} val={sp.get('val')} val_fraction={sp.get('val_fraction')} seed={sp.get('seed')}; "
        f"val indices reproduced={sp.get('val_indices_reproduced')}, train/val sets reproduced="
        f"{sp.get('train_set_reproduced')}/{sp.get('val_set_reproduced')}",
    ]
    if A.get("audio"):
        au = A["audio"]
        lines.append(f"- Audio: stereo {au['stereo_formats']}; turns {au['turn_formats']}; "
                     f"clip duration median {au['stereo_duration_sec']['median']:.2f}s, "
                     f"total {au['stereo_duration_sec']['total_hours']:.2f} h; "
                     f"duration mismatches {au['sidecar_duration_mismatches']}")
    st = A.get("speech_time", {})
    lines.append(f"- Speech time (README table reproduced={st.get('readme_reproduced')}): {st.get('computed')}")
    lines.append("")
    lines.append(f"## Errors ({len(A.get('errors', []))})")
    lines += [f"- {x}" for x in A.get("errors", [])] or ["- none"]
    lines.append("")
    lines.append(f"## Warnings ({len(A.get('warnings', []))})")
    lines += [f"- {x}" for x in A.get("warnings", [])] or ["- none"]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------
# prepare-voices
# ---------------------------------------------------------------------------


def cmd_prepare_voices(a) -> int:
    src_dir = Path(a.voice_prompts).resolve()
    manifest = read_json(src_dir / "manifest.json")
    rows = manifest.get("clips") or manifest.get("speakers") or []
    if a.order == "numeric":
        rows = sorted(rows, key=lambda r: (int(r["id"]) if str(r["id"]).isdigit() else 10**12, str(r["id"])))
    elif a.order == "lexicographic":
        rows = sorted(rows, key=lambda r: str(r["id"]))
    ds = Path(a.repo_dataset_dir).resolve()
    vdir = ds / "voice_prompts" / "libritts_r"
    clips = vdir / "clips"
    clips.mkdir(parents=True, exist_ok=True)
    speakers = []
    for r in rows:
        cand = [src_dir / Path(r["wav"]).name, src_dir.parent / r["wav"], src_dir / r["wav"]]
        wav = next((c for c in cand if c.exists()), None)
        if wav is None:
            raise SystemExit(f"voice clip for {r['id']} not found (tried {cand})")
        dst = clips / f"{r['id']}.wav"
        rt.place_file(wav, dst, "copy")
        speakers.append({"id": str(r["id"]), "wav": f"clips/{r['id']}.wav", "text": r.get("text", ""),
                         "gender": str(r.get("gender") or "").upper()})
    rt.atomic_write_json(vdir / "manifest.json", {"speakers": speakers})
    room_dst = ds / "assets" / "roomtone" / "classroom.wav"
    rt.place_file(Path(a.roomtone), room_dst, "copy")
    print(f"voices: {len(speakers)} clips ({a.order} order) -> {vdir}")
    print(f"roomtone -> {room_dst}")
    return 0


# ---------------------------------------------------------------------------
# planning
# ---------------------------------------------------------------------------


def base_run_config(a, gds, **over) -> dict:
    cfg = {
        "repo_dataset_dir": str(Path(a.repo_dataset_dir).resolve()),
        "work_dir": str((Path(a.run_dir) / "work").resolve()),
        "seed": 42, "gap_sec": gds.GAP_SEC,
        "pad_pre_max_sec": gds.PAD_PRE_MAX_SEC, "pad_post_max_sec": gds.PAD_POST_MAX_SEC,
        "user_roomtone_dbfs": gds.ROOMTONE_DBFS,
        "temperature": 0.8, "top_p": 0.95, "top_k": 50, "max_new_tokens": 2048, "best_of_two": False,
        "tts_quality_retries": int(a.tts_quality_retries),
        "llm_repo": gds.LLM_REPO, "tts_repo": gds.TTS_REPO,
        "voice_dir": str(gds.DEFAULT_VOICE_DIR), "roomtone": str(gds.DEFAULT_ROOMTONE),
        "text_prompt_template": gds.DEFAULT_TEXT_PROMPT, "text_prompt_labels": {},
        "val_fraction": 0.05, "extra_emotions": [], "tts_prefix_overrides": {},
    }
    cfg.update({k: v for k, v in over.items() if v is not None})
    return cfg


def cmd_plan_original(a) -> int:
    gds = load_gds(Path(a.repo_dataset_dir))
    run = Path(a.run_dir).resolve()
    emotions = [e.strip() for e in a.emotions.split(",") if e.strip()]
    cfg = base_run_config(a, gds, kind="original", emotions=emotions,
                          samples_per_mapping=int(a.samples_per_mapping), seed=int(a.seed))
    plan = []
    n_users = int(a.samples_per_mapping) if not a.pilot_users else min(int(a.pilot_users), int(a.samples_per_mapping))
    for curr in emotions:
        for i in range(n_users):
            plan.append({"user_id": gds.user_id_for(curr, i), "curr_emotion": curr, "index": i,
                         "topic": gds.topic_for(curr, i), "text": None, "res_emotions": list(emotions)})
    _write_plan(run, cfg, plan)
    print(f"planned {len(plan)} users -> {len(plan) * len(emotions)} duplex clips in {run}")
    return 0


def cmd_plan_extend(a) -> int:
    run = Path(a.run_dir).resolve()
    A = read_json(a.analysis)
    if A.get("errors"):
        raise SystemExit("Source analysis reported blocking errors; fix them first:\n- " + "\n- ".join(A["errors"]))
    extra = [e.strip() for e in a.extra.split(",") if e.strip()]
    overrides = json.loads(a.tts_prefix_overrides) if a.tts_prefix_overrides else {}
    gds = load_gds(Path(a.repo_dataset_dir), extra, overrides or None)
    src = Path(a.source).resolve()
    existing = A["emotions"]["labels"]
    if any(e in existing for e in extra):
        raise SystemExit(f"{extra} overlaps existing emotions {existing}")
    all_emotions = list(gds.EMOTIONS)
    if all_emotions[:len(existing)] != existing:
        raise SystemExit(f"Emotion order mismatch: generator {all_emotions} vs source {existing}")
    N = int(A["emotions"]["samples_per_mapping"])
    g = A["generator"]
    labels = json.loads(a.text_prompt_labels) if a.text_prompt_labels else {}
    cfg = base_run_config(
        a, gds, kind="extension", emotions=all_emotions, existing_emotions=existing,
        extra_emotions=extra, tts_prefix_overrides=overrides, samples_per_mapping=N,
        seed=int(g["seed"]), gap_sec=float(g["gap_sec"]),
        user_roomtone_dbfs=float(json.loads(g["user_roomtone_dbfs"])) if g.get("user_roomtone_dbfs") else None,
        text_prompt_template=g.get("text_prompt_template") or gds.DEFAULT_TEXT_PROMPT,
        text_prompt_labels=labels, val_fraction=float(A["splits"].get("val_fraction", 0.05)),
        source_dir=str(src),
    )
    users = [json.loads(x) for x in read_lines(src / "users.jsonl")]
    idx = DatasetIndex(src)
    if not users:  # rebuilt from sidecars when users.jsonl is missing
        seen = {}
        for sid in sorted(idx.stereo_json):
            m = read_json(src / idx.stereo_json[sid])
            seen.setdefault(m["user_id"], {"user_id": m["user_id"], "curr_emotion": m["styletalk"]["curr_emotion"],
                                           "topic": m["styletalk"].get("topic", ""), "text": m["turns"][0]["text"]})
        users = list(seen.values())
    by_uid = {u["user_id"]: u for u in users}
    plan = []
    n_users = N if not a.pilot_users else min(int(a.pilot_users), N)
    for curr in all_emotions:
        for i in range(n_users):
            uid = gds.user_id_for(curr, i)
            if curr in existing:
                u = by_uid.get(uid)
                if u is None:
                    raise SystemExit(f"source has no user {uid}")
                plan.append({"user_id": uid, "curr_emotion": curr, "index": i, "topic": u["topic"],
                             "text": u["text"], "res_emotions": list(extra)})
            else:
                plan.append({"user_id": uid, "curr_emotion": curr, "index": i,
                             "topic": gds.topic_for(curr, i), "text": None, "res_emotions": list(all_emotions)})
    _write_plan(run, cfg, plan)

    # Reuse the existing user takes: copy them where ensure_user_wav() looks.
    turns_dir = Path(cfg["work_dir"]) / "turns"
    turns_dir.mkdir(parents=True, exist_ok=True)
    seeded = 0
    for u in plan:
        if u["text"] is None:
            continue
        name = f"{u['user_id']}.wav"
        rel = idx.turns.get(name)
        if rel is None:
            raise SystemExit(f"missing source user turn {name}")
        if rt.place_file(src / rel, turns_dir / name, "copy") != "exists":
            seeded += 1
    n_new = sum(len(u["res_emotions"]) for u in plan)
    print(f"planned {len(plan)} users ({sum(1 for u in plan if u['text'] is None)} new) -> "
          f"{n_new} new duplex clips; seeded {seeded} existing user turns into {turns_dir}")
    return 0


def _write_plan(run: Path, cfg: dict, plan: list[dict]) -> None:
    run.mkdir(parents=True, exist_ok=True)
    (run / "plan").mkdir(exist_ok=True)
    old_cfg = run / "run_config.json"
    if old_cfg.exists():
        prev = read_json(old_cfg)
        keys = ("seed", "temperature", "top_p", "top_k", "max_new_tokens", "extra_emotions",
                "tts_prefix_overrides", "text_prompt_template", "samples_per_mapping")
        changed = [k for k in keys if prev.get(k) != cfg.get(k)]
        if changed and (run / "text_ckpt").exists():
            raise SystemExit(f"run_config differs from the existing run in {changed}. Use a new RUN dir "
                             "or delete the old one; mixing settings would make the dataset inconsistent.")
    rt.atomic_write_json(old_cfg, cfg)
    rt.write_jsonl(run / "plan" / "users_plan.jsonl", plan, ensure_ascii=False)


def cmd_consolidate_text(a) -> int:
    run = Path(a.run_dir).resolve()
    cfg = read_json(run / "run_config.json")
    plan = rt.read_jsonl(run / "plan" / "users_plan.jsonl", tolerant=False)
    recs = {}
    for p in sorted((run / "text_ckpt").glob("*.jsonl")):
        for r in rt.read_jsonl(p):
            recs.setdefault(r["user"]["user_id"], r)
    missing = [u["user_id"] for u in plan if u["user_id"] not in recs]
    if missing:
        raise SystemExit(f"{len(missing)} planned users have no text yet (e.g. {missing[:5]}); rerun the text stage")
    users, dlgs = [], []
    fb_user = fb_agent = 0
    for u in plan:
        r = recs[u["user_id"]]
        got = [d["res_emotion"] for d in r["duplexes"]]
        if got != u["res_emotions"]:
            raise SystemExit(f"{u['user_id']}: checkpoint has {got}, plan wants {u['res_emotions']}")
        users.append(r["user"])
        dlgs.extend(r["duplexes"])
        fb_user += int(bool(r.get("meta", {}).get("user_fallback")))
        fb_agent += len(r.get("meta", {}).get("agent_fallbacks", []))
    work = Path(cfg["work_dir"])
    rt.write_jsonl(work / "users.jsonl", users, ensure_ascii=False)
    rt.write_jsonl(work / "dialogues.jsonl", dlgs, ensure_ascii=False)
    stats = {"users": len(users), "dialogues": len(dlgs), "user_fallbacks": fb_user, "agent_fallbacks": fb_agent}
    rt.atomic_write_json(run / "text_stats.json", stats)
    print(f"consolidated {len(users)} users / {len(dlgs)} dialogues "
          f"(fallback lines: users={fb_user}, agents={fb_agent}) -> {work}")
    return 0


# ---------------------------------------------------------------------------
# layout
# ---------------------------------------------------------------------------


def cmd_layout(a) -> int:
    run = Path(a.run_dir).resolve()
    cfg = read_json(run / "run_config.json")
    out = Path(a.output).resolve()
    work = Path(cfg["work_dir"])
    dlgs = rt.read_jsonl(work / "dialogues.jsonl", tolerant=False)
    plan = rt.read_jsonl(run / "plan" / "users_plan.jsonl", tolerant=False)
    new_user_ids = {u["user_id"] for u in plan if not u.get("text")}
    src_idx = DatasetIndex(Path(a.source)) if a.source else None

    if src_idx is not None:
        sharded = src_idx.layout == "sharded"
        s_start = src_idx.max_shard("stereo") + 1
        t_start = src_idx.max_shard("turns") + 1
        # HF convention (verified on the published dataset): 4000 clips (8000
        # files) per stereo shard, 8000 files per turns shard.
        s_per = a.stereo_per_shard or 4000
        t_per = a.turns_per_shard or 8000
        width = src_idx.shard_width()
    else:
        sharded, s_start, t_start = True, 0, 0
        s_per, t_per, width = a.stereo_per_shard or 4000, a.turns_per_shard or 8000, 3

    stems = sorted(d["id"] for d in dlgs)
    if src_idx is not None:
        clash = [s for s in stems if s in src_idx.stereo_wav]
        if clash:
            raise SystemExit(f"{len(clash)} new ids already exist in the source (e.g. {clash[:3]})")
    samples = {}
    uid_of = {d["id"]: d["user_id"] for d in dlgs}
    for i, sid in enumerate(stems):
        d = f"stereo_wav/{s_start + i // s_per:0{width}d}" if sharded else "stereo_wav"
        samples[sid] = {"wav": f"{d}/{sid}.wav", "json": f"{d}/{sid}.json", "user_id": uid_of[sid]}

    new_turns = sorted([f"{sid}_agent.wav" for sid in stems] + [f"{u}.wav" for u in new_user_ids])
    turns = {}
    for i, name in enumerate(new_turns):
        d = f"turns/{t_start + i // t_per:0{width}d}" if sharded else "turns"
        if src_idx is not None and name in src_idx.turns:
            raise SystemExit(f"new turn file {name} already exists in the source")
        turns[name] = {"rel": f"{d}/{name}", "place": True}
    for u in plan:
        if u.get("text"):
            name = f"{u['user_id']}.wav"
            turns[name] = {"rel": src_idx.turns[name], "place": False}

    vm_dir = Path(a.voice_manifest_dir) if a.voice_manifest_dir else (Path(a.source) / "voice_prompts")
    vm = read_json(vm_dir / "manifest.json")
    voice_rel = {}
    for r in vm.get("clips") or vm.get("speakers") or []:
        voice_rel[str(r["id"])] = f"voice_prompts/{Path(r['wav']).name}"
    layout = {
        "output_dir": str(out), "link_mode": a.link_mode, "sharded": sharded,
        "stereo_start_shard": s_start, "turns_start_shard": t_start,
        "stereo_per_shard": s_per, "turns_per_shard": t_per,
        "order": [d["id"] for d in dlgs], "samples": samples, "turns": turns,
        "voice_rel": voice_rel, "roomtone_rel": "roomtone/classroom.wav",
    }
    rt.atomic_write_json(run / "layout.json", layout, indent=None)
    shards_used = sorted({v["wav"].split("/")[1] for v in samples.values()}) if sharded else ["(flat)"]
    print(f"layout: {len(samples)} clips -> stereo shards {shards_used}; {len(new_turns)} new turn files; "
          f"link_mode={a.link_mode}")
    return 0


# ---------------------------------------------------------------------------
# finalize / merge shared writers
# ---------------------------------------------------------------------------


def manifests_for(rows: list[dict], emotions: list[str], *, val_fraction: float, seed: int, gds):
    """train/val rows, split info, manifest_by_mapping (original functions/ordering)."""
    tr, va, info = gds.balanced_emotion_split(rows, val_fraction=val_fraction, seed=seed)
    by_key: dict[str, list[dict]] = collections.defaultdict(list)
    for r in rows:
        by_key[f"{r['curr_emotion']}->{r['res_emotion']}"].append(r)
    mbm = {}
    for c in emotions:
        for r in emotions:
            key = f"{c}->{r}"
            items = sorted(by_key.get(key, []), key=lambda x: gds.duplex_index(x["id"]))
            if not items:
                continue
            total = 0.0
            for it in items:
                total += float(it["duration"])
            mbm[key] = {"count": len(items), "total_duration_sec": total, "ids": [it["id"] for it in items]}
    return tr, va, info, mbm


def write_split_files(out: Path, tr, va, info, mbm, existing_mbm: dict | None = None) -> None:
    rt.atomic_write_text(out / "train.jsonl", "".join(json.dumps(r) + "\n" for r in tr))
    rt.atomic_write_text(out / "val.jsonl", "".join(json.dumps(r) + "\n" for r in va))
    rt.atomic_write_text(out / "split_manifest.json", json.dumps(info, indent=2) + "\n")
    if existing_mbm:
        merged = {}
        for k in mbm:
            merged[k] = existing_mbm.get(k, mbm[k])
        mbm = merged
    rt.atomic_write_text(out / "manifest_by_mapping.json", json.dumps(mbm, indent=2) + "\n")


def render_readme(*, emotions: list[str], n_per: int, n_train: int, n_val: int, n_preview: int,
                  speech: dict, rounding: str, title: str, extension_note: str | None) -> str:
    total = speech["total_sec"]
    hours = int(round(total / 3600.0))
    em_list = ", ".join(f"`{e}`" for e in emotions[:-1]) + f", or `{emotions[-1]}`"
    head = "| | " + " | ".join(e.capitalize() for e in emotions) + " |"
    sep = "|---|" + "|".join("---:" for _ in emotions) + "|"
    urow = "| User | " + " | ".join(fmt_hm(speech["user_sec"].get(e, 0.0), rounding) for e in emotions) + " |"
    arow = "| Agent | " + " | ".join(fmt_hm(speech["agent_sec"].get(e, 0.0), rounding) for e in emotions) + " |"
    k = len(emotions)
    per_emotion_turns = n_per * k
    note = f"\n{extension_note}\n" if extension_note else ""
    return f"""---
license: other
license_name: mixed-cc-by-4.0-and-higgs-tts-3
task_categories:
  - audio-to-audio
language:
  - en
tags:
  - speech
  - full-duplex
  - emotion
  - conversational
size_categories:
  - 10K<n<100K
pretty_name: {title}
dataset_info:
  - config_name: full
    features:
      - name: path
        dtype: audio
      - name: duration
        dtype: float64
    splits:
      - name: train
        num_examples: {n_train}
      - name: validation
        num_examples: {n_val}
  - config_name: preview
    features:
      - name: audio
        dtype: audio
      - name: duration
        dtype: float64
      - name: text_prompt
        dtype: string
      - name: id
        dtype: string
    splits:
      - name: train
        num_examples: {n_preview}
configs:
  - config_name: preview
    default: true
    data_files:
      - split: train
        path: preview.jsonl
  - config_name: full
    data_files:
      - split: train
        path: train.jsonl
      - split: validation
        path: val.jsonl
---

# {title}

About {hours} hours of English full-duplex conversations for finetuning [PersonaPlex](https://huggingface.co/nvidia/personaplex-7b-v1). Each clip is one user turn and one agent reply. Speech was synthesized with [Boson AI Higgs Audio v3 TTS 4B](https://huggingface.co/bosonai/higgs-tts-3-4b) (Higgs TTS 3). The agent was trained to follow:

`Answer with a {{emotion}} tone.`

where `{{emotion}}` is {em_list}.
{note}
Speech time by emotion, from each turn's start and end. Padding and the gap between speakers are not included. The channels overlap, so this sum is longer than the stereo timeline. Each speaker has {per_emotion_turns:,} turns in every emotion, {n_per:,} clips for each of the {k * k} user-to-agent pairs.

{head}
{sep}
{urow}
{arow}

Total speech time is {fmt_hm(total, rounding)}.

This dataset is not affiliated with NVIDIA or Boson AI. See `NOTICE`.

The dataset page opens on the `preview` subset: {n_preview} full stereo clips. The rest are in the `full` subset. Those show “Not supported with pagination yet” in the viewer.

## Layout

Stereo WAV at 24 kHz. Left channel is the agent (`SPEAKER_BROKER`). Right channel is the user (`SPEAKER_CLIENT`). A `.json` file with the same stem sits next to each WAV.

| Path | What it is |
|---|---|
| `stereo_wav/<shard>/` | Stereo clips and sidecars (`text_prompt`, alignments, voice, emotion). Shards stay under the Hub limit of 10,000 files per directory. |
| `turns/<shard>/` | The user and agent mono takes packed into each stereo clip |
| `train.jsonl`, `val.jsonl` | `{{"path": "stereo_wav/000/<id>.wav", "duration": ...}}` |
| `dialogues.jsonl`, `users.jsonl` | Plain text of the lines before TTS |
| `voice_prompts/` | LibriTTS-R reference clips used as the PersonaPlex voice prompt |
| `roomtone/classroom.wav` | Room tone mixed under the user channel |

Paths in `train.jsonl`, `val.jsonl`, sidecar `wav`, and `turns[].path` are relative to this dataset root. `voice_prompt` and `voices.*.path` are relative to the stereo file, for example `../../voice_prompts/103.wav`, because the PersonaPlex trainer joins a relative voice path onto the WAV's directory (`stereo_wav/<shard>/`).

`sphn` opens `train.jsonl` paths from the process working directory. Train with this dataset directory as the working directory, or expand those paths to absolute paths on your machine.

## License

Mixed. Synthetic speech was produced with Higgs TTS 3. Voice clips are LibriTTS-R (CC BY 4.0). Room tone is Freesound 212202 by klankbeeld (CC BY). Details and required credits are in `NOTICE`.
"""


def preview_repo_from(preview_path: Path) -> str | None:
    """Repo id used in an existing preview.jsonl (hf://datasets/<repo>@...)."""
    for line in read_lines(preview_path)[:1]:
        m = re.match(r"hf://datasets/([^@]+)@", json.loads(line).get("audio", ""))
        if m:
            return m.group(1)
    return None


def preview_rows(ids: list[str], durations: dict, prompts: dict, wav_rel: dict, repo_id: str) -> list[dict]:
    rows = []
    for sid in ids:
        if sid in wav_rel:
            rows.append({"audio": f"hf://datasets/{repo_id}@main/{wav_rel[sid]}", "duration": durations[sid],
                         "text_prompt": prompts[sid], "id": sid})
    return rows


def copy_static(src_root: Path, out: Path, link_mode: str, names=("NOTICE", ".gitattributes")) -> None:
    for n in names:
        if (src_root / n).exists():
            rt.place_file(src_root / n, out / n, "copy")
    for sub in ("voice_prompts", "roomtone"):
        if (src_root / sub).exists():
            for rel, p in walk_files(src_root / sub):
                rt.place_file(p, out / sub / rel, link_mode)


# ---------------------------------------------------------------------------
# finalize
# ---------------------------------------------------------------------------


def cmd_finalize(a) -> int:
    run = Path(a.run_dir).resolve()
    cfg = read_json(run / "run_config.json")
    layout = read_json(run / "layout.json")
    out = Path(layout["output_dir"])
    work = Path(cfg["work_dir"])
    gds = load_gds(Path(cfg["repo_dataset_dir"]), cfg.get("extra_emotions"), cfg.get("tts_prefix_overrides") or None)
    dlgs_raw = read_lines(work / "dialogues.jsonl")
    dlgs = [json.loads(x) for x in dlgs_raw]
    missing = [d["id"] for d in dlgs if not (out / layout["samples"][d["id"]]["json"]).exists()]
    if missing:
        raise SystemExit(f"{len(missing)} clips not exported yet (e.g. {missing[:5]}); rerun the align stage")
    sidecars = threads_map(lambda d: read_json(out / layout["samples"][d["id"]]["json"]), dlgs, a.threads)
    rows = [{"id": d["id"], "curr_emotion": d["curr_emotion"], "res_emotion": d["res_emotion"],
             "path": layout["samples"][d["id"]]["wav"], "duration": float(m["duration"])}
            for d, m in zip(dlgs, sidecars)]
    emotions = list(cfg["emotions"])
    tr, va, info, mbm = manifests_for(rows, emotions, val_fraction=float(cfg["val_fraction"]),
                                      seed=int(cfg["seed"]), gds=gds)
    write_split_files(out, tr, va, info, mbm)
    plan = rt.read_jsonl(run / "plan" / "users_plan.jsonl", tolerant=False)
    new_uids = {u["user_id"] for u in plan if not u.get("text")}
    users_lines = [ln for ln in read_lines(work / "users.jsonl") if json.loads(ln)["user_id"] in new_uids]
    rt.atomic_write_text(out / "users.jsonl", "".join(x + "\n" for x in users_lines))
    rt.atomic_write_text(out / "dialogues.jsonl", "".join(x + "\n" for x in dlgs_raw))

    res_dir = Path(a.resources) if a.resources else Path(cfg.get("source_dir", ""))
    copy_static(res_dir, out, layout.get("link_mode", "hardlink"))
    durations = {r["id"]: r["duration"] for r in rows}
    prompts = {d["id"]: m["text_prompt"] for d, m in zip(dlgs, sidecars)}
    wav_rel = {sid: v["wav"] for sid, v in layout["samples"].items()}
    speech = speech_stats(sidecars)
    n_per = int(cfg["samples_per_mapping"])
    original = cfg.get("kind") == "original"
    if original:
        prev_ids = [f"{p}_000" for p in PREVIEW_PAIRS_ORIGINAL]
        title = "Emotionplex duplex multispeaker"
        note = None
    else:
        extra = cfg["extra_emotions"]
        prev_ids = [f"{e}_{e}_000" for e in extra] + [f"{c}_{e}_000" for c, e in zip(("happy", "neutral"), extra)]
        title = "Emotionplex duplex multispeaker (new emotions only)"
        note = ("This folder holds only the clips added for " + ", ".join(f"`{e}`" for e in extra) +
                ". Merge it with the four-emotion dataset to get the complete grid. Turn paths of reused "
                "four-emotion user takes point at that dataset's `turns/` folder.")
    repo = a.hf_repo_id or (preview_repo_from(Path(cfg["source_dir"]) / "preview.jsonl")
                            if cfg.get("source_dir") else None)
    if not repo:
        raise SystemExit("--hf-repo-id is required (the repo id written into preview.jsonl)")
    prev = preview_rows(prev_ids, durations, prompts, wav_rel, repo)
    rt.atomic_write_text(out / "preview.jsonl", "".join(json.dumps(r) + "\n" for r in prev))
    readme = render_readme(emotions=emotions, n_per=n_per, n_train=len(tr), n_val=len(va), n_preview=len(prev),
                           speech=speech, rounding="floor", title=title, extension_note=note)
    if not original:
        readme = readme.replace(
            f"Each speaker has {n_per * len(emotions):,} turns in every emotion, {n_per:,} clips for each of the "
            f"{len(emotions) ** 2} user-to-agent pairs.",
            f"This folder adds {len(rows):,} clips ({n_per:,} for each of the {len(mbm)} new user-to-agent pairs).")
    rt.atomic_write_text(out / "README.md", readme)
    print(f"finalized {out}: {len(rows)} clips, train={len(tr)} val={len(va)} val_indices={len(info['val_indices'])}")
    return 0


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------


def legacy_normalized(meta: dict, src_idx: DatasetIndex, sid: str) -> dict | None:
    wav = str(meta.get("wav", ""))
    if wav.startswith("stereo_wav/"):
        return None
    out = dict(meta)
    out["wav"] = src_idx.stereo_wav[sid]
    for t in out.get("turns", []):
        name = Path(t["path"]).name
        if name in src_idx.turns:
            t["path"] = src_idx.turns[name]
    return out


def cmd_merge(a) -> int:
    src = Path(a.source).resolve()
    new = Path(a.new).resolve()
    out = Path(a.out).resolve()
    log = rt.setup_logging("merge", out.parent / f"{out.name}_merge.log")
    if out == src or src in out.parents:
        raise SystemExit("Merged output must not be inside the source dataset")
    run_cfg = read_json(Path(a.run_dir) / "run_config.json")
    gds = load_gds(Path(run_cfg["repo_dataset_dir"]), run_cfg.get("extra_emotions"),
                   run_cfg.get("tts_prefix_overrides") or None)
    emotions = list(run_cfg["emotions"])
    src_idx = DatasetIndex(src)
    new_idx = DatasetIndex(new)

    # 1) payload files: source first, then new shards ------------------------
    actions = collections.Counter()
    normalized = 0
    skip_top = set(METADATA_FILES)
    for rel, p in walk_files(src):
        if rel in skip_top:
            continue
        dst = out / rel
        if a.normalize_legacy_paths and rel.startswith("stereo_wav/") and rel.endswith(".json"):
            sid = Path(rel).stem
            meta = read_json(p)
            fixed = legacy_normalized(meta, src_idx, sid)
            if fixed is not None:
                rt.atomic_write_text(dst, json.dumps(fixed, indent=2) + "\n")
                normalized += 1
                continue
        actions[rt.place_file(p, dst, a.link_mode)] += 1
    for rel, p in walk_files(new):
        top = rel.split("/")[0]
        if top not in ("stereo_wav", "turns"):
            continue  # metadata/static files come from source or are regenerated below
        dst = out / rel
        if (src / rel).exists():
            raise SystemExit(f"collision: {rel} exists in both source and new data")
        actions[rt.place_file(p, dst, a.link_mode)] += 1
    log.info("payload placed: %s; legacy sidecars normalized: %d", dict(actions), normalized)

    # 2) users / dialogues -----------------------------------------------------
    def keyed(lines, key):
        return {json.loads(x)[key]: x for x in lines}

    src_users = read_lines(src / "users.jsonl")
    new_users = read_lines(new / "users.jsonl")
    src_uids = set(keyed(src_users, "user_id"))
    users_out = src_users + [x for x in new_users if json.loads(x)["user_id"] not in src_uids]
    src_d = keyed(read_lines(src / "dialogues.jsonl"), "id")
    new_d = keyed(read_lines(new / "dialogues.jsonl"), "id")
    N = int(run_cfg["samples_per_mapping"])
    dlg_out = []
    missing = []
    for c in emotions:
        for i in range(N):
            for r in emotions:
                sid = gds.duplex_id_for(c, r, i)
                line = src_d.get(sid) or new_d.get(sid)
                if line is None:
                    missing.append(sid)
                else:
                    dlg_out.append(line)
    if missing:
        raise SystemExit(f"{len(missing)} grid cells missing in merged dialogues (e.g. {missing[:5]})")
    rt.atomic_write_text(out / "users.jsonl", "".join(x + "\n" for x in users_out))
    rt.atomic_write_text(out / "dialogues.jsonl", "".join(x + "\n" for x in dlg_out))

    # 3) manifests ------------------------------------------------------------
    merged_idx = DatasetIndex(out)
    dlgs = [json.loads(x) for x in dlg_out]
    src_dur = {}
    for x in read_lines(src / "train.jsonl") + read_lines(src / "val.jsonl"):
        r = json.loads(x)
        src_dur[Path(r["path"]).stem] = r["duration"]
    log.info("reading %d sidecars for durations and speech time ...", len(dlgs))
    metas = threads_map(lambda d: read_json(out / merged_idx.stereo_json[d["id"]]), dlgs, a.threads)
    rows = []
    for d, m in zip(dlgs, metas):
        dur = src_dur.get(d["id"], float(m["duration"]))
        rows.append({"id": d["id"], "curr_emotion": d["curr_emotion"], "res_emotion": d["res_emotion"],
                     "path": merged_idx.stereo_wav[d["id"]], "duration": dur})
    split_src = read_json(src / "split_manifest.json") if (src / "split_manifest.json").exists() else {}
    tr, va, info, mbm = manifests_for(rows, emotions, val_fraction=float(split_src.get("val_fraction", 0.05)),
                                      seed=int(split_src.get("seed", 42)), gds=gds)
    existing_mbm = read_json(src / "manifest_by_mapping.json") if (src / "manifest_by_mapping.json").exists() else None
    write_split_files(out, tr, va, info, mbm, existing_mbm)

    # 4) preview + README -------------------------------------------------------
    src_prev = read_lines(src / "preview.jsonl")
    repo = a.hf_repo_id or preview_repo_from(src / "preview.jsonl")
    if not repo:
        raise SystemExit("--hf-repo-id is required (the source has no preview.jsonl to take it from)")
    prev_lines = []
    for x in src_prev:
        r = json.loads(x)
        r["audio"] = re.sub(r"hf://datasets/[^@]+@", f"hf://datasets/{repo}@", r["audio"])
        prev_lines.append(json.dumps(r))
    extra = list(run_cfg["extra_emotions"])
    new_prev = [f"{e}_{e}_000" for e in extra] + [f"{c}_{e}_000" for c, e in zip(("happy", "neutral"), extra)]
    dur_by_id = {r["id"]: r["duration"] for r in rows}
    prompt_by_id = {d["id"]: m["text_prompt"] for d, m in zip(dlgs, metas)}
    for r in preview_rows(new_prev, dur_by_id, prompt_by_id, merged_idx.stereo_wav, repo):
        prev_lines.append(json.dumps(r))
    rt.atomic_write_text(out / "preview.jsonl", "".join(x + "\n" for x in prev_lines))
    analysis = read_json(a.analysis) if a.analysis and Path(a.analysis).exists() else {}
    rounding = (analysis.get("speech_time") or {}).get("rounding_mode", "floor")
    speech = speech_stats(metas)
    readme = render_readme(
        emotions=emotions, n_per=N, n_train=len(tr), n_val=len(va), n_preview=len(prev_lines), speech=speech,
        rounding=rounding, title="Emotionplex duplex multispeaker",
        extension_note=("The " + ", ".join(f"`{e}`" for e in extra) + " classes extend the original "
                        "four-emotion release with the same generator, voices, room tone, seeds and split rule. "
                        "Clips of the original release are unchanged."))
    rt.atomic_write_text(out / "README.md", readme)
    summary = {"clips": len(rows), "train": len(tr), "val": len(va), "users": len(users_out),
               "payload_actions": dict(actions), "legacy_sidecars_normalized": normalized,
               "speech_total": fmt_hm(speech["total_sec"], rounding), "hf_repo_id_in_preview": repo}
    rt.atomic_write_json(out.parent / f"{out.name}_merge_summary.json", summary)
    print(json.dumps(summary, indent=2))
    return 0


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------


def cmd_verify(a) -> int:
    import numpy as np
    import soundfile as sf

    root = Path(a.dataset).resolve()
    run_cfg = read_json(Path(a.run_dir) / "run_config.json")
    gds = load_gds(Path(run_cfg["repo_dataset_dir"]), run_cfg.get("extra_emotions"),
                   run_cfg.get("tts_prefix_overrides") or None)
    expect = [e for e in (a.expect_emotions or "").split(",") if e] or None
    log = rt.setup_logging("verify", Path(a.report).with_suffix(".log"))
    errors: list[str] = []
    warnings: list[str] = []
    R: dict = {"dataset": str(root), "time": rt.now_iso()}

    def err(msg):
        errors.append(msg)
        if len(errors) <= 50:
            log.error(msg)

    idx = DatasetIndex(root)
    for f in METADATA_FILES:
        if not (root / f).exists():
            err(f"missing {f}")
    for sub in ("voice_prompts/manifest.json", "roomtone/classroom.wav"):
        if not (root / sub).exists():
            err(f"missing {sub}")
    for shard, c in list(idx.stereo_shards.items()) + list(idx.turn_shards.items()):
        if c > 10000:
            err(f"shard {shard} holds {c} files (> 10000 Hub limit)")
    ext = Path(a.external_root).resolve() if a.external_root else None  # partial (delta) dataset
    ext_idx = DatasetIndex(ext) if ext else None
    dlgs = [json.loads(x) for x in read_lines(root / "dialogues.jsonl")]
    users = [json.loads(x) for x in read_lines(root / "users.jsonl")]
    if ext:
        users += [json.loads(x) for x in read_lines(ext / "users.jsonl")]
    ids = [d["id"] for d in dlgs]
    if len(set(ids)) != len(ids):
        err("duplicate ids in dialogues.jsonl")
    emotions = emotion_order({d["curr_emotion"] for d in dlgs} | {d["res_emotion"] for d in dlgs})
    if expect and set(emotions) != set(expect):
        err(f"emotions {emotions} != expected {expect}")
    grid = collections.Counter((d["curr_emotion"], d["res_emotion"]) for d in dlgs)
    per = sorted(set(grid.values()))
    if len(per) != 1 or (ext is None and len(grid) != len(emotions) ** 2):
        err(f"grid not balanced/complete: {len(grid)} mappings, sizes {per}")
    N = per[0] if per else 0
    R["grid"] = {"emotions": emotions, "mappings": len(grid), "per_mapping": per}
    stray = sorted(set(idx.stereo_wav) - set(ids))
    if stray:
        err(f"{len(stray)} stereo clips not listed in dialogues.jsonl (e.g. {stray[:3]})")
    missing = [i for i in ids if i not in idx.stereo_wav or i not in idx.stereo_json]
    if missing:
        err(f"{len(missing)} dialogue ids without wav+json (e.g. {missing[:3]})")
    uids = {u["user_id"] for u in users}
    if {d["user_id"] for d in dlgs} - uids:
        err("dialogues reference users missing from users.jsonl")

    # sidecars -----------------------------------------------------------------
    present = [i for i in ids if i in idx.stereo_json]
    log.info("checking %d sidecars ...", len(present))
    metas = dict(zip(present, threads_map(lambda i: read_json(root / idx.stereo_json[i]), present, a.threads)))
    dlg_by = {d["id"]: d for d in dlgs}
    tmpl = run_cfg.get("text_prompt_template") or gds.DEFAULT_TEXT_PROMPT
    labels = run_cfg.get("text_prompt_labels") or {}
    stats = collections.Counter()
    vm = read_json(root / "voice_prompts" / "manifest.json") if (root / "voice_prompts" / "manifest.json").exists() else {}
    voice_files = {Path(r["wav"]).name for r in (vm.get("clips") or vm.get("speakers") or [])}
    new_ids = set()
    if a.new_dataset:
        new_ids = {json.loads(x)["id"] for x in read_lines(Path(a.new_dataset) / "dialogues.jsonl")}
    for sid, m in metas.items():
        d = dlg_by[sid]
        st = m.get("styletalk") or {}
        if (m.get("id"), m.get("user_id"), st.get("curr_emotion"), st.get("res_emotion")) != (
                sid, d["user_id"], d["curr_emotion"], d["res_emotion"]):
            err(f"{sid}: sidecar ids/emotions disagree with dialogues.jsonl")
        turns = m.get("turns") or []
        if len(turns) != 2 or turns[0].get("text") != d["user_text"] or turns[1].get("text") != d["agent_text"]:
            err(f"{sid}: turn texts disagree with dialogues.jsonl")
        want = gds.format_text_prompt(tmpl, labels.get(d["res_emotion"], d["res_emotion"]))
        if m.get("text_prompt") != want:
            err(f"{sid}: text_prompt {m.get('text_prompt')!r} != {want!r}")
        vp = m.get("voice_prompt")
        if not vp:
            err(f"{sid}: no voice_prompt")
        else:
            vpath = (root / os.path.dirname(idx.stereo_wav[sid]) / vp).resolve()
            if not vpath.exists():
                err(f"{sid}: voice_prompt {vp} does not resolve from the WAV directory")
            if Path(vp).name not in voice_files:
                err(f"{sid}: voice_prompt {vp} not in voice_prompts/manifest.json")
        al = m.get("alignments") or []
        words_expected = [w for t in turns for w in gds.tokenize_words(t["text"])]
        if [x[0] for x in al] != words_expected:
            err(f"{sid}: alignment words != tokenize_words(turn texts)")
        for t in turns:
            spk_words = [x for x in al if x[2] == t["speaker"]]
            for w, (s, e), _ in spk_words:
                if not (t["start"] - 1e-6 <= s <= e <= t["end"] + 0.05):
                    err(f"{sid}: word {w!r} [{s:.3f},{e:.3f}] outside turn [{t['start']:.3f},{t['end']:.3f}]")
                    break
        stats[f"aligner:{m.get('aligner')}"] += 1
        wav = str(m.get("wav", ""))
        if wav.startswith("stereo_wav/"):
            stats["paths:dataset_relative"] += 1
            if wav != idx.stereo_wav[sid]:
                err(f"{sid}: sidecar wav {wav} != actual {idx.stereo_wav[sid]}")
            for t in turns:
                if not (root / t["path"]).exists() and not (ext and (ext / t["path"]).exists()):
                    err(f"{sid}: turn path {t['path']} missing")
        else:
            stats["paths:legacy"] += 1
            if sid in new_ids:
                err(f"{sid}: new clip has legacy path {wav}")
        if sid in new_ids:
            agent_tag = (m.get("tagged_text") or {}).get("agent", "")
            want_tag = gds.wrap_emotion_tag(d["res_emotion"], d["agent_text"], seed_key=f"{sid}:agent")
            if agent_tag != want_tag:
                err(f"{sid}: tagged_text.agent differs from the generator's tags")
            if m.get("aligner") not in ("mms", "mms+proportional", "proportional") or "aligner_stats" not in m:
                err(f"{sid}: new clip lacks MMS alignment fields")
    R["sidecars"] = dict(stats)

    # manifests -----------------------------------------------------------------
    tr = [json.loads(x) for x in read_lines(root / "train.jsonl")]
    va = [json.loads(x) for x in read_lines(root / "val.jsonl")]
    tp, vp_ = {r["path"] for r in tr}, {r["path"] for r in va}
    if tp & vp_:
        err("train/val overlap")
    if tp | vp_ != {idx.stereo_wav[i] for i in present}:
        err("train+val do not cover exactly the dataset clips")
    for r in tr + va:
        sid = Path(r["path"]).stem
        if sid in metas and abs(float(r["duration"]) - float(metas[sid]["duration"])) > 1e-9:
            err(f"{sid}: manifest duration != sidecar duration")
            break
    sm = read_json(root / "split_manifest.json") if (root / "split_manifest.json").exists() else {}
    vi = set(sm.get("val_indices", []))
    leak = [r["path"] for r in tr if gds.duplex_index(Path(r["path"]).stem) in vi]
    if leak:
        err(f"{len(leak)} train clips use val user indices (leakage)")
    per_map_val = collections.Counter(
        f"{dlg_by[Path(r['path']).stem]['curr_emotion']}->{dlg_by[Path(r['path']).stem]['res_emotion']}"
        for r in va if Path(r["path"]).stem in dlg_by)
    if len(set(per_map_val.values())) > 1:
        err(f"val not balanced across mappings: {dict(per_map_val)}")
    R["splits"] = {"train": len(tr), "val": len(va), "val_per_mapping": sorted(set(per_map_val.values())),
                   "val_indices": len(vi)}
    if a.source:
        s_tr = {json.loads(x)["path"] for x in read_lines(Path(a.source) / "train.jsonl")}
        s_va = {json.loads(x)["path"] for x in read_lines(Path(a.source) / "val.jsonl")}
        if not s_tr <= tp:
            err(f"{len(s_tr - tp)} original train clips are no longer in train")
        if not s_va <= vp_:
            err(f"{len(s_va - vp_)} original val clips are no longer in val")
        R["splits"]["original_assignment_preserved"] = s_tr <= tp and s_va <= vp_

    # audio headers -------------------------------------------------------------
    def info(rel):
        try:
            i = sf.info(str(root / rel))
            return rel, i.samplerate, i.channels, i.subtype, i.frames
        except Exception as exc:
            return rel, None, None, f"ERROR {exc}", 0
    s_info = threads_map(info, [idx.stereo_wav[i] for i in present], a.threads)
    t_rel = sorted(idx.turns.values())
    t_info = threads_map(info, t_rel, a.threads)
    bad_s = [x for x in s_info if (x[1], x[2], x[3]) != (24000, 2, "PCM_16")]
    bad_t = [x for x in t_info if (x[1], x[2], x[3]) != (24000, 1, "PCM_16")]
    if bad_s:
        err(f"{len(bad_s)} stereo WAVs not 24 kHz/stereo/PCM_16 (e.g. {bad_s[:2]})")
    if bad_t:
        err(f"{len(bad_t)} turn WAVs not 24 kHz/mono/PCM_16 (e.g. {bad_t[:2]})")
    dur_bad = 0
    for rel, sr, ch, sub, frames in s_info:
        sid = Path(rel).stem
        if abs(frames / 24000.0 - float(metas[sid]["duration"])) > 2.0 / 24000:
            dur_bad += 1
    if dur_bad:
        err(f"{dur_bad} stereo WAV lengths differ from sidecar duration")
    R["audio_headers"] = {"stereo": len(s_info), "turns": len(t_info), "bad_stereo": len(bad_s),
                          "bad_turns": len(bad_t), "duration_mismatch": dur_bad}

    # deep audio ----------------------------------------------------------------
    deep_ids: list[str] = []
    if a.deep_audio == "all":
        deep_ids = present
    elif a.deep_audio == "new":
        deep_ids = [i for i in present if i in new_ids] or present
        if a.sample_existing:
            import random

            rest = [i for i in present if i not in new_ids]
            random.Random(0).shuffle(rest)
            deep_ids += rest[: a.sample_existing]

    def deep(sid):
        m = metas[sid]
        x, sr = sf.read(str(root / idx.stereo_wav[sid]), dtype="float32", always_2d=True)
        issues = []
        if not np.isfinite(x).all():
            issues.append("non-finite samples")
        left, right = x[:, 0], x[:, 1]
        peak = float(np.max(np.abs(x))) if x.size else 0.0
        if peak > 0.951:
            issues.append(f"peak {peak:.3f} > 0.95")
        a0 = int(round(float(m["turns"][1]["start"]) * sr))
        a1 = int(round(float(m["turns"][1]["end"]) * sr))
        u0 = int(round(float(m["turns"][0]["start"]) * sr))
        u1 = int(round(float(m["turns"][0]["end"]) * sr))
        outside = np.concatenate([left[:max(a0 - 2, 0)], left[a1 + 2:]])
        if outside.size and float(np.max(np.abs(outside))) > 1e-3:
            issues.append("agent channel not silent outside the agent turn")

        def db(seg):
            return 20 * math.log10(float(np.sqrt(np.mean(seg.astype(np.float64) ** 2))) + 1e-12) if seg.size else -240.0
        agent_db, user_db = db(left[a0:a1]), db(right[u0:u1])
        bed_db = db(right[:u0]) if u0 > sr // 50 else None
        if agent_db < -45:
            issues.append(f"agent turn nearly silent ({agent_db:.1f} dBFS)")
        if user_db < -45:
            issues.append(f"user turn nearly silent ({user_db:.1f} dBFS)")
        if bed_db is not None and bed_db < -100:
            issues.append("room-tone bed missing on the user channel")
        dur_a = (a1 - a0) / sr
        chars = len(re.sub(r"\s+", " ", m["turns"][1]["text"]))
        cps = chars / max(dur_a, 1e-3)
        score = gds.score_tts_candidate(left[a0:a1], m["tagged_text"]["agent"], sr)
        return sid, issues, cps, score, agent_db, user_db

    weak = []
    if deep_ids:
        log.info("deep audio check on %d clips ...", len(deep_ids))
        res = threads_map(deep, deep_ids, max(4, a.threads // 2))
        cps_out = 0
        for sid, issues, cps, score, adb, udb in res:
            for i in issues:
                (err if sid in new_ids or a.deep_audio == "all" else warnings.append)(f"{sid}: {i}")
            if cps < 4.0 or cps > 28.0:
                cps_out += 1
            if score <= -1e5:
                weak.append(sid)
        if weak:
            warnings.append(f"{len(weak)} agent turns score as weak TTS takes (e.g. {weak[:5]})")
        if cps_out:
            warnings.append(f"{cps_out} agent turns with speaking rate outside 4-28 chars/s")
        R["deep_audio"] = {"checked": len(deep_ids), "weak_agent_takes": len(weak), "rate_outliers": cps_out}

    # source untouched ------------------------------------------------------------
    if a.snapshot:
        ok, diff = check_snapshot(Path(a.snapshot))
        R["source_unchanged"] = ok
        if not ok:
            err(f"source dataset changed since analysis: {diff[:5]}")

    R["errors"] = errors
    R["warnings"] = warnings
    R["ok"] = not errors
    rt.atomic_write_json(Path(a.report), R)
    print(json.dumps({k: v for k, v in R.items() if k not in ("errors", "warnings")}, indent=2))
    print(f"errors: {len(errors)}  warnings: {len(warnings)}")
    for x in errors[:30]:
        print("  ERROR", x)
    for x in warnings[:30]:
        print("  WARN ", x)
    return 0 if not errors else 1


def check_snapshot(path: Path) -> tuple[bool, list[str]]:
    snap = read_json(path)
    root = Path(snap["root"])
    diff = []
    seen = set()
    for rel, size, mtime in snap["files"]:
        p = root / rel
        seen.add(rel)
        try:
            st = p.stat()
        except FileNotFoundError:
            diff.append(f"deleted {rel}")
            continue
        if st.st_size != size or st.st_mtime_ns != mtime:
            diff.append(f"modified {rel}")
    for rel, _ in walk_files(root):
        if rel not in seen:
            diff.append(f"added {rel}")
    return not diff, diff


def cmd_check_snapshot(a) -> int:
    ok, diff = check_snapshot(Path(a.snapshot))
    print("source unchanged" if ok else f"SOURCE CHANGED: {len(diff)} differences, e.g. {diff[:10]}")
    return 0 if ok else 1


# ---------------------------------------------------------------------------
# models
# ---------------------------------------------------------------------------


def cmd_download_models(a) -> int:
    """Pre-fetch every model the generator loads, record resolved revisions."""
    from huggingface_hub import HfApi, snapshot_download

    api = HfApi()
    report: dict = {"time": rt.now_iso(), "models": {}}
    repos = [a.llm_repo, a.tts_repo]
    for repo in repos:
        print(f"downloading {repo} ...", flush=True)
        path = snapshot_download(repo)
        sha = api.model_info(repo).sha
        report["models"][repo] = {"path": path, "sha": sha}
        print(f"  {repo} @ {sha} -> {path}", flush=True)
    tts_cfg = read_json(Path(report["models"][a.tts_repo]["path"]) / "config.json")
    codec = tts_cfg.get("audio_tokenizer_id")
    report["tts_config"] = {"transformers_version": tts_cfg.get("transformers_version"), "audio_tokenizer_id": codec,
                            "sample_rate": tts_cfg.get("sample_rate")}
    if codec:
        print(f"downloading codec {codec} ...", flush=True)
        path = snapshot_download(codec)
        report["models"][codec] = {"path": path, "sha": api.model_info(codec).sha}
    import torchaudio

    print("downloading torchaudio MMS_FA aligner ...", flush=True)
    torchaudio.pipelines.MMS_FA.get_model(with_star=False)
    report["models"]["torchaudio.pipelines.MMS_FA"] = {"torch_home": os.environ.get("TORCH_HOME")}
    if a.dataset_resources:
        out = Path(a.dataset_resources)
        print(f"downloading voice prompts + room tone from {a.dataset_repo} ...", flush=True)
        snapshot_download(repo_id=a.dataset_repo, repo_type="dataset", local_dir=str(out),
                          allow_patterns=["voice_prompts/*", "roomtone/*", "NOTICE", ".gitattributes"])
        n = len(list((out / "voice_prompts").glob("*.wav")))
        report["dataset_resources"] = {"repo": a.dataset_repo, "dir": str(out), "voice_clips": n,
                                       "sha": api.dataset_info(a.dataset_repo).sha}
        print(f"  {n} voice clips -> {out / 'voice_prompts'}")
    rt.atomic_write_json(Path(a.report), report)
    print(json.dumps(report, indent=2))
    return 0


def cmd_check_tags(a) -> int:
    """Show the TTS tags each emotion uses and confirm the TTS vocab has them."""
    from transformers import AutoTokenizer

    import ep_emotions

    extra = [e for e in (a.extra or "").split(",") if e]
    overrides = json.loads(a.tts_prefix_overrides) if a.tts_prefix_overrides else None
    gds = load_gds(Path(a.repo_dataset_dir), extra, overrides)
    tok = AutoTokenizer.from_pretrained(gds.TTS_REPO, trust_remote_code=True)
    vocab = tok.get_added_vocab()
    emo_tags = sorted(t for t in vocab if t.startswith("<|emotion:"))
    print("TTS emotion tokens:", ", ".join(emo_tags))
    rep = ep_emotions.tts_tags_report(gds, tok)
    bad = 0
    for e, r in rep.items():
        print(f"  {e:9s} tags={r['tags']} missing={r['missing_in_tts_vocab']}")
        bad += len(r["missing_in_tts_vocab"])
    if bad:
        print("ERROR: some tags are not TTS special tokens (they would be read out literally)")
        return 1
    print("all emotion/prosody/sfx tags are native TTS tokens")
    return 0


# ---------------------------------------------------------------------------
# upload
# ---------------------------------------------------------------------------


def cmd_upload(a) -> int:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN") or None)
    who = api.whoami()
    print(f"authenticated as {who.get('name')}")
    api.create_repo(a.repo_id, repo_type="dataset", private=bool(a.private), exist_ok=True)
    print(f"uploading {a.dataset} -> datasets/{a.repo_id} (resumable; unchanged files are skipped)")
    api.upload_large_folder(repo_id=a.repo_id, repo_type="dataset", folder_path=str(a.dataset),
                            num_workers=int(a.num_workers), print_report=True,
                            ignore_patterns=[".cache/**", "*.tmp-*", "**/.*.tmp-*"])
    print(f"done: https://huggingface.co/datasets/{a.repo_id}")
    return 0


# ---------------------------------------------------------------------------


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("analyze-source")
    s.add_argument("--source", required=True)
    s.add_argument("--repo-dataset-dir", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--audio-scan", choices=("none", "headers"), default="headers")
    s.add_argument("--threads", type=int, default=32)

    s = sub.add_parser("prepare-voices")
    s.add_argument("--voice-prompts", required=True)
    s.add_argument("--roomtone", required=True)
    s.add_argument("--repo-dataset-dir", required=True)
    s.add_argument("--order", choices=("numeric", "manifest", "lexicographic"), default="numeric")

    for name in ("plan-original", "plan-extend"):
        s = sub.add_parser(name)
        s.add_argument("--run-dir", required=True)
        s.add_argument("--repo-dataset-dir", required=True)
        s.add_argument("--tts-quality-retries", type=int, default=2)
        s.add_argument("--pilot-users", type=int, default=0,
                       help="Plan only the first K users per emotion (audition runs in a separate RUN dir)")
        if name == "plan-original":
            s.add_argument("--samples-per-mapping", type=int, default=1500)
            s.add_argument("--emotions", default="happy,sad,angry,neutral")
            s.add_argument("--seed", type=int, default=42)
        else:
            s.add_argument("--source", required=True)
            s.add_argument("--analysis", required=True)
            s.add_argument("--extra", default="surprise,disgust")
            s.add_argument("--tts-prefix-overrides", default="")
            s.add_argument("--text-prompt-labels", default="")

    s = sub.add_parser("consolidate-text")
    s.add_argument("--run-dir", required=True)

    s = sub.add_parser("layout")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--output", required=True)
    s.add_argument("--source", default=None)
    s.add_argument("--voice-manifest-dir", default=None)
    s.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    s.add_argument("--stereo-per-shard", type=int, default=0)
    s.add_argument("--turns-per-shard", type=int, default=0)

    s = sub.add_parser("finalize")
    s.add_argument("--run-dir", required=True)
    s.add_argument("--resources", default=None, help="Folder with voice_prompts/, roomtone/, NOTICE, .gitattributes")
    s.add_argument("--hf-repo-id", default=None)
    s.add_argument("--threads", type=int, default=32)

    s = sub.add_parser("merge")
    s.add_argument("--source", required=True)
    s.add_argument("--new", required=True)
    s.add_argument("--out", required=True)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--analysis", default=None)
    s.add_argument("--link-mode", choices=("hardlink", "copy"), default="hardlink")
    s.add_argument("--normalize-legacy-paths", action="store_true")
    s.add_argument("--hf-repo-id", default=None)
    s.add_argument("--threads", type=int, default=32)

    s = sub.add_parser("verify")
    s.add_argument("--dataset", required=True)
    s.add_argument("--run-dir", required=True)
    s.add_argument("--report", required=True)
    s.add_argument("--source", default=None)
    s.add_argument("--new-dataset", default=None)
    s.add_argument("--snapshot", default=None)
    s.add_argument("--expect-emotions", default=None)
    s.add_argument("--external-root", default=None,
                   help="For a delta folder: dataset whose users/turns it references (partial grid allowed)")
    s.add_argument("--deep-audio", choices=("none", "new", "all"), default="new")
    s.add_argument("--sample-existing", type=int, default=200)
    s.add_argument("--threads", type=int, default=32)

    s = sub.add_parser("check-snapshot")
    s.add_argument("--snapshot", required=True)

    s = sub.add_parser("download-models")
    s.add_argument("--llm-repo", default="Qwen/Qwen2.5-3B-Instruct")
    s.add_argument("--tts-repo", default="multimodalart/higgs-audio-v3-tts-4b-transformers")
    s.add_argument("--dataset-resources", default=None)
    s.add_argument("--dataset-repo", default="frabonzi/emotionplex-duplex-multispeaker")
    s.add_argument("--report", required=True)

    s = sub.add_parser("check-tags")
    s.add_argument("--repo-dataset-dir", required=True)
    s.add_argument("--extra", default="")
    s.add_argument("--tts-prefix-overrides", default="")

    s = sub.add_parser("upload")
    s.add_argument("--dataset", required=True)
    s.add_argument("--repo-id", required=True)
    s.add_argument("--private", action="store_true")
    s.add_argument("--num-workers", type=int, default=8)

    a = p.parse_args()
    fn = {
        "analyze-source": cmd_analyze_source, "prepare-voices": cmd_prepare_voices,
        "plan-original": cmd_plan_original, "plan-extend": cmd_plan_extend,
        "consolidate-text": cmd_consolidate_text, "layout": cmd_layout, "finalize": cmd_finalize,
        "merge": cmd_merge, "verify": cmd_verify, "check-snapshot": cmd_check_snapshot, "upload": cmd_upload,
        "download-models": cmd_download_models, "check-tags": cmd_check_tags,
    }[a.cmd]
    sys.exit(fn(a))


if __name__ == "__main__":
    main()
