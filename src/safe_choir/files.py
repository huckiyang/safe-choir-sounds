"""Bounded-memory audio file processing."""

import math
from fractions import Fraction
from pathlib import Path

import soundfile as sf

from . import NoiseGenerator, PrivacyFilter


def _spans(windows, rate, frames, base):
    """Translate seconds to disjoint sample ranges, rounding protection outwards."""
    intervals = []
    for pair in windows:
        try:
            left, right = pair
            start = Fraction(str(left)) * rate
            end = Fraction(str(right)) * rate
        except (ValueError, TypeError, ZeroDivisionError, OverflowError) as error:
            raise ValueError(
                "use a pair of finite seconds for each Strict window"
            ) from error
        if not 0 <= start < end <= frames:
            raise ValueError(
                "Strict windows must satisfy 0 <= start < end <= file duration"
            )
        intervals.append((math.floor(start), math.ceil(end)))
    if base == "strict":
        return [(frames, base)]
    spans = []
    cursor = 0
    for start, end in sorted(intervals):
        if cursor < start:
            spans.append((start, base))
        if end > cursor:
            if spans and spans[-1][1] == "strict":
                spans.pop()
            spans.append((end, "strict"))
            cursor = end
    if cursor < frames:
        spans.append((frames, base))
    return spans


def _process(src, dest, guard, spans):
    # Keep one filter for the entire file. Strict input
    # must never enter the adaptive state used for subsequent audio.
    cursor = 0
    for end, mode in spans:
        guard.set_mode(mode)
        while cursor < end:
            chunk = src.read(min(8192, end - cursor), dtype="float32", always_2d=True)
            if not len(chunk):
                raise ValueError("unexpected end of audio")
            dest.write(guard.process(chunk))
            cursor += len(chunk)


def _writer(path, rate):
    if Path(path).suffix.lower() != ".wav":
        raise ValueError("output must have a .wav extension")
    # Exclusive creation also protects the original if paths alias.
    return sf.SoundFile(
        path, "x", samplerate=rate, channels=1, subtype="PCM_24", format="WAV"
    )


def protect(source, output, *, strict_windows=(), **options):
    """Write a new mono WAV. Each (start, end) pair in seconds overrides mode with Strict."""
    with sf.SoundFile(source) as src:
        spans = _spans(
            strict_windows, src.samplerate, src.frames, options.get("mode", "balanced")
        )
        guard = PrivacyFilter(sample_rate=src.samplerate, **options)
        with _writer(output, src.samplerate) as dest:
            _process(src, dest, guard, spans)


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
