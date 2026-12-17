"""Bounded-memory audio file processing."""

import math
from pathlib import Path

import soundfile as sf

from . import NoiseGenerator, PrivacyFilter


def _writer(path, rate):
    if Path(path).suffix.lower() != ".wav":
        raise ValueError("output must have a .wav extension")
    # Exclusive creation also protects the original if paths alias.
    return sf.SoundFile(
        path, "x", samplerate=rate, channels=1, subtype="PCM_24", format="WAV"
    )


def protect(source, output, **options):
    """Write a new mono WAV, preserving sample rate and frame count."""
    with sf.SoundFile(source) as src:
        guard = PrivacyFilter(sample_rate=src.samplerate, **options)
        with _writer(output, src.samplerate) as dest:
            for chunk in src.blocks(blocksize=8192, dtype="float32", always_2d=True):
                dest.write(guard.process(chunk))


def generate(output, seconds, sample_rate=48000, **options):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("duration must be positive and finite")
    noise = NoiseGenerator(sample_rate=sample_rate, **options)
    remaining = round(sample_rate * seconds)
    if not remaining:
        raise ValueError("duration is shorter than one sample")
    with _writer(output, sample_rate) as dest:
        while remaining:
            size = min(8192, remaining)
            dest.write(noise.generate(size))
            remaining -= size
