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
python -m unittest discover -s tests -t .   # 8 tests, no model needed
python run.py --data speechocean762 --model base.en          # add --limit 20 for a quick try
python report.py --data speechocean762 --model base.en
```

`run.py` downloads the Whisper weights on first use, caches every transcript in
`results/<model>.jsonl` and resumes if stopped.

## Results

RESULTS_PENDING

## Limits

- Expert word scores are the ground truth. A word scored 0-3 can still sound close to the target, so no ASR should catch all of them.
- speechocean762 speakers are mostly Mandarin L1, many of them children. Stimuler's users differ.
- The silence clips are generated, not real room recordings.
- This tests Whisper, not the audio LLMs in Stimuler's post. It checks whether their findings carry over to a cheaper model.
