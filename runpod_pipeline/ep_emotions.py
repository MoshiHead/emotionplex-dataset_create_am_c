"""Extra emotion classes for EmotionPlex (surprise, disgust).

The original generator (generate_dataset_multi_spk.py) hard-codes four
classes in module-level tables: EMOTIONS, TTS_EMOTION_CHOICES, TTS_TAG_PREFIX,
SFX_CHOICES, MAPPING_HINTS, the two system prompts, and the fallback lines.
Every function in that module reads those tables at call time, so extending
them on the imported module is enough. The file itself stays unmodified.

`install(gds, ["surprise", "disgust"])`:
  * appends the new labels to EMOTIONS (existing order and topic offsets kept:
    surprise -> offset 4, disgust -> offset 5 in topic_for),
  * adds Higgs TTS tags. `<|emotion:surprise|>` and `<|emotion:disgust|>` are
    native tokens in the Higgs TTS 3 tokenizer and are listed in the official
    model card. The prefix pattern copies the original "sad" prefix design:
    emotion tag first, then sentence-level prosody tags,
  * adds MAPPING_HINTS and deterministic fallbacks for all 20 new pairs,
  * extends the "never name the emotion" rule in both system prompts and the
    validator to the new words (surprised, disgusted, ...).

Running with no extra emotions leaves the module byte-for-byte equivalent to
the original behavior.
"""

from __future__ import annotations

import copy
import re

ORIGINAL_EMOTIONS = ("happy", "sad", "angry", "neutral")

# Per-emotion profile. Keys mirror the original tables.
EXTRA_EMOTION_PROFILES: dict[str, dict] = {
    "surprise": {
        # Sampled when no full prefix is set (same mechanism as happy/angry).
        "tts_emotion_choices": ("surprise",),
        # Full prefix (same mechanism as the original sad prefix).
        "tts_tag_prefix": "<|emotion:surprise|><|prosody:expressive_high|>",
        # No dedicated Higgs sfx exists for a gasp; keep turns clean.
        "sfx_choices": (),
        # Forms that must not open the line / be announced ("I'm surprised").
        "word_forms": ("surprise", "surprised"),
        "fallback_user": "Wait, you won't believe what just happened with {topic}!",
    },
    "disgust": {
        "tts_emotion_choices": ("disgust",),
        "tts_tag_prefix": "<|emotion:disgust|><|prosody:expressive_high|>",
        "sfx_choices": (),
        "word_forms": ("disgust", "disgusted"),
        "fallback_user": "Ugh, the whole thing with {topic} was honestly gross.",
    },
}

# (curr_emotion, res_emotion) -> reply guidance, in the style of MAPPING_HINTS.
EXTRA_MAPPING_HINTS: dict[tuple[str, str], str] = {
    ("happy", "surprise"): (
        "Keep their news as good news; react with genuine astonishment, "
        "as if you never saw it coming — not doubt or suspicion."
    ),
    ("happy", "disgust"): (
        "Stay clear their news is good; aim your distaste at something gross or "
        "off-putting connected to it — never at them or their success."
    ),
    ("sad", "surprise"): (
        "React with shocked disbelief that this happened to them; stay caring, "
        "never treat their pain as exciting."
    ),
    ("sad", "disgust"): (
        "Show revulsion at whatever or whoever caused their pain; stay on their side."
    ),
    ("angry", "surprise"): (
        "React with stunned disbelief at what happened; it is shocking, not funny."
    ),
    ("angry", "disgust"): (
        "Share revulsion at the unfair or gross behavior they describe; don't attack them."
    ),
    ("neutral", "surprise"): (
        "React with genuine astonishment at a specific detail they mentioned."
    ),
    ("neutral", "disgust"): (
        "React with distaste at an off-putting detail in what they raised."
    ),
    ("surprise", "happy"): (
        "Share their astonishment with delight when the twist is good; "
        "stay supportive if it is not."
    ),
    ("surprise", "sad"): (
        "Reply subdued; the unexpected news leaves you a little heavy. "
        "Do not misread good news as bad."
    ),
    ("surprise", "angry"): (
        "Reply with heat about the unexpected unfairness in it — not at them."
    ),
    ("surprise", "neutral"): (
        "Stay calm; acknowledge the twist and ask a practical follow-up."
    ),
    ("surprise", "surprise"): (
        "Match their astonishment; you can hardly believe it either."
    ),
    ("surprise", "disgust"): (
        "React with distaste to an off-putting part of the unexpected news, not to them."
    ),
    ("disgust", "happy"): (
        "Lighten the mood with warmth or humor without dismissing how gross it was."
    ),
    ("disgust", "sad"): (
        "Reply quietly; it leaves you a bit down too. No forced cheer."
    ),
    ("disgust", "angry"): (
        "Share outrage at the gross or unacceptable behavior; don't attack them."
    ),
    ("disgust", "neutral"): (
        "Stay even; ask what happened next or what they plan to do."
    ),
    ("disgust", "surprise"): (
        "React with shocked disbelief that something like that actually happened."
    ),
    ("disgust", "disgust"): (
        "Share their revulsion; agree it is gross."
    ),
}

# Deterministic fallbacks when Qwen output fails validation twice.
EXTRA_FALLBACK_AGENT: dict[tuple[str, str], str] = {
    ("happy", "surprise"): "Wait, really? I honestly did not see that coming!",
    ("happy", "disgust"): (
        "Good for you, though the way they handled it before honestly grossed me out."
    ),
    ("sad", "surprise"): "Wait, that actually happened? I can't believe it.",
    ("sad", "disgust"): "Ugh, the way they treated you is just gross.",
    ("angry", "surprise"): "Hold on, they really did that? I'm stunned.",
    ("angry", "disgust"): "That's revolting, nobody should be treated like that.",
    ("neutral", "surprise"): "Wait, seriously? I never would have guessed that.",
    ("neutral", "disgust"): "Ew, that part sounds pretty gross, honestly.",
    ("surprise", "happy"): "No way, that's wonderful, I love that for you!",
    ("surprise", "sad"): "Wow, I didn't expect that, and it leaves me a little down.",
    ("surprise", "angry"): "That's unbelievable, and honestly it makes me mad.",
    ("surprise", "neutral"): "Huh, okay, so what happens next?",
    ("surprise", "surprise"): "Wait, what? I can't believe it either!",
    ("surprise", "disgust"): "Ugh, that twist is honestly kind of gross.",
    ("disgust", "happy"): "Okay, gross, but at least it makes a funny story now!",
    ("disgust", "sad"): "That's awful, it honestly makes me feel a bit down.",
    ("disgust", "angry"): "That's completely unacceptable, it makes me furious.",
    ("disgust", "neutral"): "Okay, so what did you end up doing about it?",
    ("disgust", "surprise"): "Wait, that really happened? I'm shocked.",
    ("disgust", "disgust"): "Ew, that's absolutely gross, I'd feel the same.",
}

_PROMPT_EMOTION_LIST = "happy/sad/angry/neutral"
_INSTALLED_ATTR = "_EP_EXTRA_EMOTIONS"


def install(gds, extra: list[str] | tuple[str, ...], *, profiles: dict | None = None,
            tts_prefix_overrides: dict | None = None) -> list[str]:
    """Register extra emotion classes on the imported original module.

    ``profiles`` / ``tts_prefix_overrides`` let the notebook tune the TTS tag
    prefix per emotion without editing this file. Returns the full label list.
    """
    extra = [e.strip().lower() for e in extra if e and e.strip()]
    if not extra:
        return list(gds.EMOTIONS)
    if getattr(gds, _INSTALLED_ATTR, None) is not None:
        if list(getattr(gds, _INSTALLED_ATTR)) == extra:
            return list(gds.EMOTIONS)
        raise RuntimeError("ep_emotions.install() already applied with different emotions")

    profs = copy.deepcopy(EXTRA_EMOTION_PROFILES)
    for name, prof in (profiles or {}).items():
        profs.setdefault(name, {}).update(prof)
    for name, prefix in (tts_prefix_overrides or {}).items():
        profs.setdefault(name, {})["tts_tag_prefix"] = prefix

    if tuple(gds.EMOTIONS[:4]) != ORIGINAL_EMOTIONS:
        raise RuntimeError(f"Unexpected original EMOTIONS {gds.EMOTIONS!r}")
    unknown = [e for e in extra if e not in profs]
    if unknown:
        raise ValueError(f"No profile for {unknown}; define it in ep_emotions.EXTRA_EMOTION_PROFILES")
    clash = [e for e in extra if e in gds.EMOTIONS]
    if clash:
        raise ValueError(f"{clash} already in EMOTIONS")

    all_emotions = tuple(gds.EMOTIONS) + tuple(extra)
    gds.EMOTIONS = all_emotions

    for e in extra:
        p = profs[e]
        gds.TTS_EMOTION_CHOICES[e] = tuple(p.get("tts_emotion_choices", ()))
        if p.get("tts_tag_prefix"):
            gds.TTS_TAG_PREFIX[e] = p["tts_tag_prefix"]
        if p.get("sfx_choices"):
            gds.SFX_CHOICES[e] = tuple(tuple(x) for x in p["sfx_choices"])

    for key, hint in EXTRA_MAPPING_HINTS.items():
        if key[0] in all_emotions and key[1] in all_emotions:
            gds.MAPPING_HINTS.setdefault(key, hint)

    # "Never name or announce the emotion (do not say happy/sad/angry/neutral)."
    new_list = "/".join(all_emotions)
    for attr in ("USER_SYSTEM_PROMPT", "AGENT_SYSTEM_PROMPT"):
        text = getattr(gds, attr)
        if _PROMPT_EMOTION_LIST not in text:
            raise RuntimeError(f"{attr} no longer contains {_PROMPT_EMOTION_LIST!r}")
        setattr(gds, attr, text.replace(_PROMPT_EMOTION_LIST, new_list))

    # Validator: also reject announcing the new emotions in inflected forms.
    orig_validate = gds.validate_utterance
    forms_by_emotion = {e: tuple(profs[e].get("word_forms", (e,))) for e in extra}

    def validate_utterance(text: str, *, emotion: str, max_chars: int = 280):
        out = orig_validate(text, emotion=emotion, max_chars=max_chars)
        if out is None or emotion not in forms_by_emotion:
            return out
        low = out.lower()
        for form in forms_by_emotion[emotion]:
            if re.search(rf"\b{re.escape(form)}\b", low) and (
                low.startswith(form) or f"i am {form}" in low or f"i'm {form}" in low
            ):
                return None
        return out

    validate_utterance.__wrapped__ = orig_validate  # type: ignore[attr-defined]
    gds.validate_utterance = validate_utterance

    orig_fallback_user = gds._fallback_user_line
    orig_fallback_agent = gds._fallback_agent_reply

    def _fallback_user_line(emotion: str, topic: str) -> str:
        if emotion in profs and emotion not in ORIGINAL_EMOTIONS:
            return profs[emotion]["fallback_user"].format(topic=topic)
        return orig_fallback_user(emotion, topic)

    def _fallback_agent_reply(curr_emotion: str, res_emotion: str, user_text: str) -> str:
        key = (curr_emotion, res_emotion)
        if key in EXTRA_FALLBACK_AGENT:
            return EXTRA_FALLBACK_AGENT[key]
        return orig_fallback_agent(curr_emotion, res_emotion, user_text)

    gds._fallback_user_line = _fallback_user_line
    gds._fallback_agent_reply = _fallback_agent_reply
    setattr(gds, _INSTALLED_ATTR, tuple(extra))
    return list(all_emotions)


def tts_tags_report(gds, tokenizer=None) -> dict:
    """Which tags each emotion will use, and whether the TTS vocab knows them."""
    report = {}
    vocab = set(tokenizer.get_added_vocab()) if tokenizer is not None else None
    for e in gds.EMOTIONS:
        prefix = gds.TTS_TAG_PREFIX.get(e)
        choices = gds.TTS_EMOTION_CHOICES.get(e, ())
        tags = re.findall(r"<\|[^|]+\|>", prefix) if prefix else [f"<|emotion:{c}|>" for c in choices]
        for sfx, _ in gds.SFX_CHOICES.get(e, ()):
            tags.append(f"<|sfx:{sfx}|>")
        missing = [t for t in tags if vocab is not None and t not in vocab]
        report[e] = {"prefix": prefix, "choices": list(choices), "tags": tags, "missing_in_tts_vocab": missing}
    return report
