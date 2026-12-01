# RunPod pipeline sources

The two notebooks at the repository root are generated from this folder:

```bash
python runpod_pipeline/build_notebooks.py
```

The build embeds each `ep_*.py` module into the notebooks as a `%%writefile` cell. On RunPod, the notebook clones
`mago-research/emotionplex` and writes these modules into the clone's `dataset/` folder, next to the original
generator. Edit the modules here and rebuild; don't edit the embedded copies in the notebooks.

| File | Role |
|---|---|
| `ep_runtime.py` | Logging, atomic writes, crash-tolerant JSONL checkpoints, GPU inventory and worker planning, progress/ETA |
| `ep_emotions.py` | Registers `surprise` / `disgust` in the original generator's tables (TTS tags, hints, fallbacks, validator) |
| `ep_mms_align.py` | MMS_FA word alignment used by the published sidecars (`"aligner": "mms"`) |
| `ep_worker.py` | One worker process per GPU slot; stages `text`, `tts`, `align` |
| `ep_orchestrator.py` | Multi-GPU scheduling, restarts, OOM back-off, retry rounds, live `progress/*.json` |
| `ep_dataset.py` | Source analysis, planning, Hugging Face layout, finalize, merge, verify, upload |
| `ep_generate_extended.py` | Runs the original `main()` with the extra emotions registered |

## What was verified against the published dataset

These checks ran on files from `frabonzi/emotionplex-duplex-multispeaker`:

- **Seed and padding.** Seed 42 with the default pads reproduces `pad_pre_sec` / `pad_post_sec` and the turn timeline
  of every sampled sidecar.
- **Voice pool order.** The pool must be sorted by numeric speaker id. That order reproduces every sampled voice pair;
  the manifest order reproduces none.
- **Validation split.** `balanced_emotion_split(seed=42)` reproduces the published validation indices.
- **Manifest totals.** The `manifest_by_mapping.json` duration totals match bit for bit.
- **Shard layout.** Stems are sorted lexicographically, with 4,000 clips per stereo shard and 8,000 files per turns
  shard.
- **MMS alignment.** `ep_mms_align.py` matches the published alignments to float precision (one turn in 17 differed
  by a single 20 ms frame), including the proportional fallback for turns that contain digits.
- **Emotion tokens.** `<|emotion:surprise|>` and `<|emotion:disgust|>` are native tokens of the Higgs TTS 3 tokenizer.
- **Software stack.** With `transformers==5.5.4`, the TTS remote code builds the 4.04B-parameter model and the codec
  class `HiggsAudioV2TokenizerModel` is available.
