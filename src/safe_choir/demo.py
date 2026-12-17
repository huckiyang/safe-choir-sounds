"""Offline listening demo. No microphone, network or example recordings."""

from base64 import b64encode
from importlib.metadata import version
from importlib.resources import files
from io import BytesIO
import json
from pathlib import Path
import secrets

import numpy as np
import soundfile as sf

from . import DEFAULT_PROFILES, EVENT_PROFILES, NoiseGenerator, PrivacyFilter


RATE = 24000


def _scene():
    """Three different synthetic sounds with short gaps and gentle edges."""
    chunks = []
    for name in ("typing", "writing", "impact"):
        x = NoiseGenerator(name, sample_rate=RATE).generate(RATE)
        x *= min(
            0.017 / max(float(x.std()), 1e-8), 0.6 / max(float(abs(x).max()), 1e-8)
        )
        x[-RATE // 8 :] = 0
        ramp = np.linspace(0, 1, RATE // 100)
        x[: len(ramp)] *= ramp
        x[-RATE // 8 - len(ramp) : -RATE // 8] *= ramp[::-1]
        chunks.append(x)
    return np.concatenate(chunks)


def _track(scene, profiles, seed):
    guard = PrivacyFilter(sample_rate=RATE, mode="off", profiles=profiles, seed=seed)
    parts = []
    for mode in ("off", "balanced", "strict"):
        guard.set_mode(mode)
        parts.append(guard.process(scene))
    audio = np.concatenate(parts)
    buf = BytesIO()
    sf.write(buf, audio, RATE, format="WAV", subtype="PCM_24")
    peaks = np.max(abs(audio.reshape(300, -1)), axis=1)
    return {
        "wav": b64encode(buf.getvalue()).decode("ascii"),
        "peaks": peaks.round(5).tolist(),
    }


def write_demo(output="safe-choir-demo.html"):
    """Build a self-contained synthetic comparison and return its absolute path."""
    path = Path(output)
    if path.suffix.lower() != ".html":
        raise ValueError("demo output must have an .html extension")
    scene = _scene()
    seed = secrets.randbits(64)
    tracks = {
        "balanced": _track(scene, DEFAULT_PROFILES, seed),
        "events": _track(scene, EVENT_PROFILES, seed),
    }
    page = files("safe_choir").joinpath("demo.html.in").read_text(encoding="utf-8")
    page = page.replace("@VERSION@", version("safe-choir")).replace(
        "@TRACKS@", json.dumps(tracks)
    )
    with path.open("x", encoding="utf-8") as f:
        f.write(page)
    return path.resolve()
