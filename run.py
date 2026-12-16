"""Run Whisper on every clip under every condition and cache the raw output.

    python run.py --data /path/to/speechocean762 --model base.en

Results go to results/<model>.jsonl, one line per (clip, condition). A rerun
skips what is already there, so it can be stopped and resumed.
"""
import argparse
import json
import time
from pathlib import Path

from said_vs_meant import asr
from said_vs_meant.data import learner_clips, silence_clips


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path, help="speechocean762 checkout")
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--device", default="cpu", help="cpu, or cuda if faster-whisper's GPU libs are set up")
    ap.add_argument("--out", default=Path("results"), type=Path)
    ap.add_argument("--n-correct", type=int, default=150)
    ap.add_argument("--limit", type=int, default=0, help="only the first N clips (smoke test)")
    args = ap.parse_args()

    clips = learner_clips(args.data, args.n_correct) + silence_clips(args.out / "silence_wavs")
    if args.limit:
        clips = clips[: args.limit]
    args.out.mkdir(parents=True, exist_ok=True)
    out_file = args.out / f"{args.model}.jsonl"
    done = set()
    if out_file.exists():
        for line in out_file.read_text().splitlines():
            r = json.loads(line)
            done.add((r["clip_id"], r["condition"]))

    model = asr.load(args.model, args.device)
    t0, n = time.time(), 0
    with out_file.open("a") as f:
        for clip in clips:
            for cond in asr.CONDITIONS:
                if (clip.clip_id, cond) in done:
                    continue
                res = asr.transcribe(model, str(clip.path), cond, " ".join(clip.target).lower())
                f.write(json.dumps({"clip_id": clip.clip_id, "kind": clip.kind, "condition": cond, **res}) + "\n")
                f.flush()
                n += 1
                if n % 100 == 0:
                    print(f"{n} runs, {time.time() - t0:.0f}s", flush=True)
    print(f"done: {n} new runs in {time.time() - t0:.0f}s -> {out_file}")


if __name__ == "__main__":
    main()
