"""Score the cached Whisper output.

    python report.py --data /path/to/speechocean762 --model base.en
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

from said_vs_meant import lexicon
from said_vs_meant.checker import flag, slots
from said_vs_meant.data import learner_clips, silence_clips


def pct(a: int, b: int) -> str:
    return f"{100 * a / b:.1f}% ({a}/{b})" if b else "n/a"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--model", default="base.en")
    ap.add_argument("--out", default=Path("results"), type=Path)
    ap.add_argument("--n-correct", type=int, default=150)
    ap.add_argument("--json", action="store_true")
    args = ap.parse_args()

    lex = lexicon.load(args.data / "resource" / "lexicon.txt")
    clips = {c.clip_id: c for c in learner_clips(args.data, args.n_correct) + silence_clips(args.out / "silence_wavs")}
    runs = defaultdict(dict)
    for line in (args.out / f"{args.model}.jsonl").read_text().splitlines():
        r = json.loads(line)
        runs[r["condition"]][r["clip_id"]] = r

    report = {"model": args.model}

    # 1. Raw transcript vs target: does Whisper write what was said, or what was meant?
    for cond in ("script", "no_script", "hear_first"):
        c = defaultdict(int)
        for cid, r in runs[cond].items():
            clip = clips.get(cid)
            if not clip:
                continue
            if clip.kind == "silence":
                c["sil"] += 1
                c["sil_text"] += bool(r["words"])
                continue
            ss = slots(r, clip.target)
            any_diff = False
            for i, s in enumerate(ss):
                lab = clip.label(i)
                if lab == "mistake":
                    c["mis"] += 1
                    c["mis_dictionary"] += s.same
                elif lab == "correct":
                    c["cor"] += 1
                    c["cor_diff"] += not s.same
                    any_diff |= not s.same
            if all(a == 10 for a in clip.word_acc):
                c["clean_utt"] += 1
                c["clean_utt_diff"] += any_diff
        report[cond] = {
            "mistakes_written_as_dictionary_word": pct(c["mis_dictionary"], c["mis"]),
            "mistakes_written_differently": pct(c["mis"] - c["mis_dictionary"], c["mis"]),
            "correct_words_written_differently": pct(c["cor_diff"], c["cor"]),
            "fully_correct_clips_with_a_difference": pct(c["clean_utt_diff"], c["clean_utt"]),
            "silent_clips_with_text": pct(c["sil_text"], c["sil"]),
        }

    # 2. The hear-first checker at a few confidence gates.
    checker = {}
    for min_prob in (0.0, 0.5, 0.7, 0.85):
        c = defaultdict(int)
        for cid, r in runs["hear_first"].items():
            clip = clips.get(cid)
            if not clip:
                continue
            if clip.kind == "silence":
                c["sil"] += 1
                c["sil_flag"] += bool(r["words"])
                continue
            any_flag = False
            for i, s in enumerate(slots(r, clip.target)):
                f = flag(s, lex, min_prob)
                lab = clip.label(i)
                if lab == "mistake":
                    c["mis"] += 1
                    c["tp"] += f
                elif lab == "correct":
                    c["cor"] += 1
                    c["fp"] += f
                    any_flag |= f
            if all(a == 10 for a in clip.word_acc):
                c["clean_utt"] += 1
                c["clean_utt_flag"] += any_flag
        checker[str(min_prob)] = {
            "mistakes_caught": pct(c["tp"], c["mis"]),
            "correct_words_flagged": pct(c["fp"], c["cor"]),
            "fully_correct_clips_flagged": pct(c["clean_utt_flag"], c["clean_utt"]),
            "precision_on_scored_words": f"{c['tp'] / (c['tp'] + c['fp']):.2f}" if c["tp"] + c["fp"] else "n/a",
            "silent_clips_with_text": pct(c["sil_flag"], c["sil"]),
        }
    report["hear_first_checker_by_confidence_gate"] = checker

    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(f"Model: {args.model}\n")
    for cond in ("script", "no_script", "hear_first"):
        print(f"[{cond}]")
        for k, v in report[cond].items():
            print(f"  {k:40s} {v}")
    print("\n[hear-first checker]")
    for g, row in checker.items():
        print(f"  gate {g}: " + ", ".join(f"{k} {v}" for k, v in row.items()))


if __name__ == "__main__":
    main()
