"""Word alignment for EmotionPlex sidecars with torchaudio MMS_FA.

The public dataset (frabonzi/emotionplex-duplex-multispeaker) ships sidecars
with ``"aligner": "mms"`` and an ``aligner_stats`` block, while the GitHub
generator writes ``"aligner": "proportional"``. The alignment pass is not in
the repository. This module reproduces it from the published data:

* each turn's mono take (turns/*.wav, 24 kHz) is resampled to 16 kHz with
  ``torchaudio.functional.resample`` and passed through
  ``torchaudio.pipelines.MMS_FA`` (``with_star=False``),
* words come from the generator's own ``tokenize_words`` (same word list as
  the proportional alignments), lower-cased for the MMS dictionary,
* ``forced_align`` + ``merge_tokens``; a word spans its first..last char span,
  ``t = turn_start + ratio * frame / 16000`` with
  ``ratio = n_samples_16k / n_frames``,
* a turn whose words contain characters outside the MMS dictionary (digits,
  for example) or that fails to align falls back to the generator's
  ``proportional_word_timings`` over [turn.start, turn.end],
* ``aligner`` is "mms" (all turns), "mms+proportional" (mixed), or
  "proportional" (none). ``aligner_stats`` = {mms_turns, proportional_turns,
  n_words}.

Checked against 17 published turns: 16 match to float precision (<2e-15 s);
one differs by a single 20 ms frame, consistent with CPU/GPU numeric noise in
the emission. Turns with digits fall back exactly as in the published data.
"""

from __future__ import annotations

import numpy as np
import torch

SR_IN = 24_000
SR_MMS = 16_000


class MMSAligner:
    def __init__(self, device: str | torch.device | None = None):
        import torchaudio

        self.torchaudio = torchaudio
        self.F = torchaudio.functional
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        bundle = torchaudio.pipelines.MMS_FA
        self.model = bundle.get_model(with_star=False).to(self.device).eval()
        self.dictionary = bundle.get_dict(star=None)
        self._has_forced_align = hasattr(self.F, "forced_align") and hasattr(self.F, "merge_tokens")

    # -- core ------------------------------------------------------------- #
    def can_align(self, words: list[str]) -> bool:
        if not words:
            return False
        for w in words:
            for c in w.lower():
                if c == "-" or c not in self.dictionary:
                    return False
        return True

    @torch.inference_mode()
    def align_words(self, wav: np.ndarray, words: list[str], sr: int = SR_IN):
        """Return [(word, start_sec, end_sec)] relative to the clip, or None."""
        if not self.can_align(words):
            return None
        x = torch.from_numpy(np.asarray(wav, dtype=np.float32).reshape(-1)).unsqueeze(0)
        if x.numel() == 0:
            return None
        if sr != SR_MMS:
            x = self.F.resample(x, sr, SR_MMS)
        emission, _ = self.model(x.to(self.device))
        norm = [w.lower() for w in words]
        tokens = [self.dictionary[c] for w in norm for c in w]
        if emission.size(1) < len(tokens):
            return None
        spans = self._token_spans(emission, tokens)
        if spans is None or len(spans) != len(tokens):
            return None
        ratio = x.size(1) / emission.size(1)
        out = []
        i = 0
        for w, n in zip(words, (len(w) for w in norm)):
            ws = spans[i:i + n]
            i += n
            out.append((w, ratio * ws[0][0] / SR_MMS, ratio * ws[-1][1] / SR_MMS))
        return out

    def _token_spans(self, emission: torch.Tensor, tokens: list[int]):
        if self._has_forced_align:
            try:
                targets = torch.tensor([tokens], dtype=torch.int32, device=emission.device)
                ali, scores = self.F.forced_align(emission, targets, blank=0)
                spans = self.F.merge_tokens(ali[0], scores[0].exp())
                return [(s.start, s.end) for s in spans]
            except Exception:
                return None
        return _viterbi_spans(emission[0].float().cpu(), tokens)


def _viterbi_spans(log_probs: torch.Tensor, tokens: list[int], blank: int = 0):
    """Pure-torch CTC forced alignment (fallback if torchaudio drops forced_align)."""
    T = log_probs.size(0)
    S = 2 * len(tokens) + 1
    ext = [blank] * S
    for i, t in enumerate(tokens):
        ext[2 * i + 1] = t
    lp = log_probs[:, ext]  # [T, S]
    neg = float("-inf")
    alpha = torch.full((T, S), neg)
    back = torch.zeros((T, S), dtype=torch.long)
    alpha[0, 0] = lp[0, 0]
    if S > 1:
        alpha[0, 1] = lp[0, 1]
    for t in range(1, T):
        prev = alpha[t - 1]
        stay = prev
        step = torch.cat([torch.tensor([neg]), prev[:-1]])
        skip = torch.cat([torch.tensor([neg, neg]), prev[:-2]])
        allow_skip = torch.tensor(
            [s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] for s in range(S)]
        )
        skip = torch.where(allow_skip, skip, torch.tensor(neg))
        cand = torch.stack([stay, step, skip])
        best, arg = cand.max(dim=0)
        alpha[t] = best + lp[t]
        back[t] = arg
    end = S - 1 if S == 1 or alpha[T - 1, S - 1] >= alpha[T - 1, S - 2] else S - 2
    if alpha[T - 1, end] == neg:
        return None
    path = [0] * T
    s = end
    for t in range(T - 1, -1, -1):
        path[t] = s
        s -= int(back[t, s])
    spans = []
    t = 0
    while t < T:
        s = path[t]
        if ext[s] == blank:
            t += 1
            continue
        start = t
        while t + 1 < T and path[t + 1] == s:
            t += 1
        spans.append((start, t + 1))
        t += 1
    return spans


def align_sidecar(meta: dict, turn_wavs: dict[int, np.ndarray], aligner: MMSAligner, gds,
                  cache: dict | None = None) -> dict:
    """Recompute ``alignments`` / ``aligner`` / ``aligner_stats`` for one sidecar.

    ``turn_wavs`` maps turn index -> mono 24 kHz waveform. ``cache`` (optional)
    keeps clip-relative results per turn file, since one user take is shared
    by every agent emotion of that user. Returns a new dict with the original
    key order; ``aligner_stats`` is appended last, as in the published sidecars.
    """
    alignments: list[list] = []
    mms_turns = 0
    prop_turns = 0
    for turn in meta["turns"]:
        start = float(turn["start"])
        end = float(turn["end"])
        words = gds.tokenize_words(turn["text"])
        key = (str(turn.get("path", "")).replace("\\", "/").rsplit("/", 1)[-1], turn["text"])
        if cache is not None and key in cache:
            res = cache[key]
        else:
            res = None
            wav = turn_wavs.get(int(turn["index"]))
            if wav is not None:
                try:
                    res = aligner.align_words(wav, words)
                except Exception:
                    res = None
            if cache is not None:
                if len(cache) > 256:
                    cache.clear()
                cache[key] = res
        if res is not None:
            mms_turns += 1
            for w, s, e in res:
                alignments.append([w, [float(start + s), float(start + e)], turn["speaker"]])
        else:
            prop_turns += 1
            for w, s, e in gds.proportional_word_timings(words, start, end):
                alignments.append([w, [float(s), float(e)], turn["speaker"]])
    if mms_turns and prop_turns:
        label = "mms+proportional"
    elif mms_turns:
        label = "mms"
    else:
        label = "proportional"
    out = dict(meta)
    out["alignments"] = alignments
    out["aligner"] = label
    out.pop("aligner_stats", None)
    out["aligner_stats"] = {
        "mms_turns": mms_turns,
        "proportional_turns": prop_turns,
        "n_words": len(alignments),
    }
    return out
