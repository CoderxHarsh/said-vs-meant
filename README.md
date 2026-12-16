# Said vs meant: does Whisper write what a learner said, or what they meant?

## The problem

Stimuler's post [Audio LLMs hear what you meant, not what you said](https://stimuler.tech/ml-blog/audio-llms-hear-what-you-meant)
(15 Dec 2026) found that audio LLMs make poor pronunciation tutors in three ways:

- with the target sentence in the prompt, they write the dictionary word instead of the mistake the learner made
- they write text for silent clips
- they flag correct, accented learner speech, where the bar a tutor needs is at most 10% false alarms

The post tests eight audio LLMs. Many tutor apps use Whisper instead, so this repo asks whether the
same failures show up in the cheap open model. It also tries the fix the post argues for: listen
first without the script, and stay quiet unless the model clearly heard a different word.

## Data

[speechocean762](https://github.com/jimbozhang/speechocean762) (CC BY 4.0): read English from non-native
speakers, scored by experts word by word. From the test split:

- **Mistake words:** 858 words scored 0-3 ("more than 30% of phones wrong, or said as another word")
- **Correct words:** 3,148 words scored 10 ("pronunciation of the word is perfect")
- **Clips:** all 469 test clips with a mistake word, plus 150 clips where every word scored 10 (seeded sample)
- **Silence:** 60 generated clips with nobody speaking (digital silence, faint hiss, 50 Hz hum)

Words scored 4-9 count as accented and are not scored either way.

## Three conditions

| Condition | What Whisper gets |
|---|---|
| `script` | the audio, plus the target sentence as its prompt, like a tutor app that tells the model what the learner was asked to read |
| `no_script` | the audio only |
| `hear_first` | the audio only, with Whisper's voice-activity filter so silent stretches are cut before decoding |

## The hear-first checker

`said_vs_meant/checker.py` transcribes without the script, lines the words up with the target
sentence, and flags a target word only when:

1. the model heard a different word, or nothing, in its place
2. the heard word is not a homophone of the target ("bear" heard as "bare" passes), using the lexicon that ships with the dataset
3. Whisper's own confidence in the heard word is above a gate; when it is unsure, the checker says nothing

The report sweeps that gate to show the trade-off between catching mistakes and false alarms.

## How to run

From inside this repo:

```bash
git clone --depth 1 https://github.com/jimbozhang/speechocean762   # about 1.2 GB, git-ignored
uv venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
uv pip install -r requirements.txt
python -m unittest discover -s tests -t .   # 9 tests, no model needed
python run.py --data speechocean762 --model base.en          # add --limit 20 for a quick try
python report.py --data speechocean762 --model base.en
```

`run.py` downloads the Whisper weights on first use, caches every transcript in
`results/<model>.jsonl` and resumes if stopped.

## Results

Whisper `base.en` (int8, CPU), run on 619 learner clips and 60 silent clips, 2,037 runs in total. Mistake words: 858. Correct words: 3,148.

### 1. The script makes Whisper repair mistakes

| | `script` | `no_script` | `hear_first` |
|---|---|---|---|
| Mistake written as the dictionary word | **61.4%** (527/858) | 15.5% (133/858) | 15.4% (132/858) |
| Correct word written as something else | 3.1% (98/3,148) | 21.5% (676/3,148) | 21.4% (673/3,148) |
| Perfectly read clip with at least one word changed | 4.7% (7/150) | 47.3% (71/150) | 46.7% (70/150) |
| Silent clip that gets text | 78.3% (47/60) | 78.3% (47/60) | **0.0%** (0/60) |

With the target sentence in its prompt, Whisper writes the correct word for 61% of real mistakes,
four times as often as without it. This is the same effect Stimuler found in audio LLMs. The script
also hides most of Whisper's own errors on correct speech, so a tutor built this way looks accurate
on good readers and misses most mistakes.

Without the script, Whisper writes 85% of mistakes as something else, but it also changes 21% of
words that experts scored perfect. 47% of perfectly read clips would get a false alarm, against
Stimuler's bar of 10% or less.

Whisper writes text for 78% of clips where nobody speaks, with or without the script. Its
voice-activity filter fixes that completely (0 of 60).

### 2. The hear-first checker does not reach the 10% bar

| Confidence gate | Mistakes caught | Correct words flagged | Perfect clips flagged | Precision |
|---|---|---|---|---|
| 0.0 | 84.1% (722/858) | 21.1% (663/3,148) | 46.7% (70/150) | 0.52 |
| 0.5 | 46.9% (402/858) | 11.8% (370/3,148) | 35.3% (53/150) | 0.52 |
| 0.7 | 31.8% (273/858) | 7.5% (237/3,148) | 28.0% (42/150) | 0.54 |
| 0.85 | 20.9% (179/858) | 4.4% (140/3,148) | 22.0% (33/150) | 0.56 |

Raising the gate cuts false alarms, but it cuts caught mistakes faster, and precision stays near
0.5 at every gate. At its strictest the checker still flags 22% of perfectly read clips. That is
worse than simply giving Whisper the script (38.6% of mistakes caught, 4.7% of perfect clips flagged).

### What this says

- Taking the script away is not enough on its own. A general speech recogniser like `base.en`
  mishears too much accented speech, so without the script it raises false alarms, and with it it
  repairs mistakes. Neither is a usable tutor.
- The silence problem has a cheap fix: a voice-activity filter before decoding.
- The result supports the direction in Stimuler's post: judge pronunciation with a scorer that
  aligns the audio to the expected phones, and keep free-form transcription out of the decision.

### How I'd push the false alarms down

None of these is built yet. Each would be measured on the same clips against the same 10% bar.

1. **Use the script to know where to listen, not what to hear.** Force-align the audio to the
   target's phones and score each phone (goodness of pronunciation), so a word is judged by its
   sounds and not by what a recogniser guesses.
2. **Compare the target against the best alternative.** Score how likely the audio is under the
   target word versus the word Whisper heard, and flag only when the alternative wins by a clear margin.
3. **Set the threshold on held-out data.** Tune it on speechocean762's train split to hit at most
   10% flagged perfect clips, then report how many mistakes it catches at that bar on the test split.
4. **Try a stronger recogniser.** `base.en` is small. Most of its 21% errors on perfect words are its
   own mishearing of accented and children's speech, which a larger model should cut.

## Limits

- Expert word scores are the ground truth. A word scored 0-3 can still sound close to the target, so no ASR should catch all of them.
- speechocean762 speakers are mostly Mandarin L1, many of them children. Stimuler's users differ.
- The silence clips are generated, not real room recordings.
- This tests Whisper, not the audio LLMs in Stimuler's post. It checks whether their findings carry over to a cheaper model.
