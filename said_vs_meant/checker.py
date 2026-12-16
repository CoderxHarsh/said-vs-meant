"""The 'hear first' word checker.

Transcribe without the script, line the result up with the target sentence,
and flag a target word only when the model clearly heard something else.
Two guards keep false alarms down:
  - homophone pass: "bear" heard as "bare" is the same sounds, not a mistake
  - confidence gate: if Whisper itself is unsure of the word it wrote, stay quiet
"""
from .align import Slot, align
from .lexicon import homophones
from .textnorm import normalize


def heard_words(asr: dict) -> list[tuple[str, float | None]]:
    """Normalized (word, prob) pairs from an ASR result."""
    out = []
    for raw, prob in asr["words"]:
        for tok in normalize(raw):
            out.append((tok, prob))
    return out


def slots(asr: dict, target: list[str]) -> list[Slot]:
    return align(target, heard_words(asr))


def flag(slot: Slot, lex: dict, min_prob: float) -> bool:
    if slot.same:
        return False
    if slot.heard is None:          # nothing heard where the word should be
        return True
    if homophones(slot.target, slot.heard, lex):
        return False
    return (slot.prob or 0.0) >= min_prob
