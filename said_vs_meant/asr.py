"""Whisper (via faster-whisper) under three conditions.

script    : the target sentence is given to the model as its prompt, the
            way a tutor app tells the model what the learner was asked to say.
no_script : the model only hears the audio.
hear_first: audio only, plus Whisper's voice-activity filter, so stretches
            with no speech are cut before decoding. The checker uses this.
"""
from faster_whisper import WhisperModel

CONDITIONS = ("script", "no_script", "hear_first")


def load(model_name: str = "base.en", device: str = "cpu", threads: int = 4) -> WhisperModel:
    compute = "int8" if device == "cpu" else "float16"
    return WhisperModel(model_name, device=device, compute_type=compute, cpu_threads=threads)


def transcribe(model: WhisperModel, path: str, condition: str, target_text: str = "") -> dict:
    if condition not in CONDITIONS:
        raise ValueError(condition)
    prompt = None
    if condition == "script" and target_text:
        prompt = target_text.capitalize() + "."
    segments, _ = model.transcribe(
        path,
        language="en",
        beam_size=5,
        temperature=0.0,
        condition_on_previous_text=False,
        initial_prompt=prompt,
        word_timestamps=True,
        vad_filter=(condition == "hear_first"),
    )
    words, text = [], []
    for seg in segments:
        text.append(seg.text)
        for w in seg.words or []:
            words.append([w.word.strip(), round(float(w.probability), 4)])
    return {"text": " ".join(t.strip() for t in text).strip(), "words": words}
