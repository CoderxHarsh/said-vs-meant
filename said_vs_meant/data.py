"""Clips used in the test: real learner speech from speechocean762, plus silence."""
import json
import random
import wave
from dataclasses import dataclass, field
from pathlib import Path

MISTAKE_MAX = 3   # word accuracy 0-3: wrong phones or another word (dataset rubric)
CORRECT = 10      # word accuracy 10: "pronunciation of the word is perfect"


@dataclass
class Clip:
    clip_id: str
    path: Path
    kind: str                     # "learner" or "silence"
    target: list[str] = field(default_factory=list)
    word_acc: list[int] = field(default_factory=list)

    def label(self, i: int) -> str:
        """mistake / correct / accented (in between, not scored)."""
        a = self.word_acc[i]
        if a <= MISTAKE_MAX:
            return "mistake"
        if a == CORRECT:
            return "correct"
        return "accented"


def learner_clips(root: Path, n_correct: int = 150, seed: int = 7) -> list[Clip]:
    """All test-split clips with at least one mistake word, plus a seeded
    sample of fully correct clips (every word scored 10)."""
    scores = json.loads((root / "resource" / "scores.json").read_text())
    wavs = dict(l.split("\t") for l in (root / "test" / "wav.scp").read_text().splitlines())
    mistakes, correct = [], []
    for utt in sorted(wavs):
        words = scores[utt]["words"]
        clip = Clip(utt, root / wavs[utt].strip(), "learner",
                    [w["text"].upper() for w in words], [int(w["accuracy"]) for w in words])
        if any(a <= MISTAKE_MAX for a in clip.word_acc):
            mistakes.append(clip)
        elif all(a == CORRECT for a in clip.word_acc):
            correct.append(clip)
    random.Random(seed).shuffle(correct)
    return mistakes + correct[:n_correct]


def _write_wav(path: Path, samples: list[int], rate: int = 16000) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(b"".join(int(s).to_bytes(2, "little", signed=True) for s in samples))


def silence_clips(out_dir: Path, n_each: int = 20, seed: int = 11) -> list[Clip]:
    """Digital silence, faint hiss (about -60 dBFS) and room hum (-45 dBFS),
    2 to 5 seconds each. Nobody speaks in any of them."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    clips = []
    for kind, amp in (("zero", 0), ("hiss", 33), ("hum", 180)):
        for i in range(n_each):
            path = out_dir / f"silence_{kind}_{i:02d}.wav"
            if not path.exists():
                n = int(16000 * rng.uniform(2, 5))
                if kind == "hum":
                    import math
                    s = [amp * math.sin(2 * math.pi * 50 * t / 16000) + rng.gauss(0, amp / 3) for t in range(n)]
                else:
                    s = [rng.gauss(0, amp) if amp else 0 for _ in range(n)]
                _write_wav(path, s)
            clips.append(Clip(path.stem, path, "silence"))
    return clips
