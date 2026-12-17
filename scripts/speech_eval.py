"""Evaluate English command WER locally with eSpeak NG and cached Whisper weights."""

import argparse
import ctypes as ct
import json
from pathlib import Path

import espeakng_loader
import jiwer
import numpy as np
from scipy.signal import resample_poly
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor

from safe_choir import PrivacyFilter


COMMANDS = [
    "please open the calendar and show my meetings for tomorrow",
    "find the last report in the downloads folder",
    "move the picture to the left side of the screen",
    "make a new document and change the title",
    "stop the timer and close the window",
    "check my schedule for next week",
    "make the text larger and save the file",
    "turn down the volume and pause the music",
]

HOLDOUT = [
    "show me all the messages from yesterday",
    "move this folder to the desktop",
    "save a copy of the current draft",
    "read the first paragraph of this page",
    "switch back to the previous tab",
    "put the two windows side by side",
    "start a new email to the design team",
    "bring up the settings for my microphone",
    "schedule a call for next monday morning",
    "play the next song on this album",
    "highlight the last line of the document",
    "open the notes from the meeting this afternoon",
]


def speech():
    lib = espeakng_loader.load_library()
    rate = lib.espeak_Initialize(2, 0, espeakng_loader.get_data_path().encode(), 0)
    if rate <= 0:
        raise RuntimeError("eSpeak NG initialization failed")
    chunks = []

    @ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_int, ct.c_void_p)
    def receive(samples, count, events):
        if samples and count:
            chunks.append(ct.string_at(samples, count * 2))
        return 0

    lib.espeak_SetSynthCallback(receive)
    try:
        for index, command in enumerate(COMMANDS):
            chunks.clear()
            voice = b"en-us" if index % 2 == 0 else b"en"
            if lib.espeak_SetVoiceByName(voice):
                raise RuntimeError("missing English voice")
            data = command.encode()
            if lib.espeak_Synth(data, len(data) + 1, 0, 1, 0, 1, None, None):
                raise RuntimeError("speech synthesis failed")
            raw = np.frombuffer(b"".join(chunks), dtype=np.int16).astype("f")
            x = resample_poly(raw, 48000, rate)
            yield 0.7 * x / np.max(np.abs(x))
    finally:
        lib.espeak_Terminate()


def signals():
    corpus = {"clean": [], "balanced": [], "overlap": [], "overlap_balanced": []}
    for i, x in enumerate(speech()):
        rng = np.random.default_rng(i)
        overlap = x.copy()
        for start in range(0, len(x) - 960, 7200):
            overlap[start : start + 960] += (
                0.04 * rng.normal(size=960) * np.exp(-np.arange(960) / 200)
            )
        for name, audio in [
            ("clean", x),
            ("balanced", x),
            ("overlap", overlap),
            ("overlap_balanced", overlap),
        ]:
            if "balanced" in name:
                audio = PrivacyFilter(seed=i + 1).process(audio)
            corpus[name].append(resample_poly(audio, 1, 3))
    return corpus


@torch.inference_mode()
def evaluate(path, corpus):
    processor = WhisperProcessor.from_pretrained(path, local_files_only=True)
    model = WhisperForConditionalGeneration.from_pretrained(
        path, local_files_only=True
    ).eval()
    settings = (
        {"language": "en", "task": "transcribe"}
        if getattr(model.generation_config, "is_multilingual", False)
        else {}
    )
    result = {}
    for key, audio in corpus.items():
        inputs = processor(
            audio, sampling_rate=16000, return_tensors="pt", return_attention_mask=True
        )
        tokens = model.generate(**inputs, max_new_tokens=48, **settings)
        decoded = processor.batch_decode(tokens, skip_special_tokens=True)
        hypotheses = [processor.tokenizer.basic_normalize(t).strip() for t in decoded]
        result[key] = round(100 * jiwer.wer(COMMANDS, hypotheses), 2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "models", type=Path, nargs="+", help="local Whisper checkpoint folders"
    )
    parser.add_argument(
        "--holdout", action="store_true", help="use a separate command list"
    )
    args = parser.parse_args()
    paths = args.models
    if args.holdout:
        COMMANDS = HOLDOUT
    torch.set_num_threads(4)
    corpus = signals()
    for path in paths:
        print(json.dumps({path.name: evaluate(path, corpus)}), flush=True)
