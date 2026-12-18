"""Stateful local masking of normalized floating-point PCM."""

import math
import operator
import secrets
from collections.abc import Iterable

import numpy as np

from . import _native

__all__ = ["NoiseGenerator", "PrivacyFilter", "EVENT_PROFILES"]

MODES = ("off", "balanced", "strict")
PROFILES = ("white", "pink", "band", "adaptive", "typing", "writing", "impact", "click")
EVENT_PROFILES = ("typing", "writing", "impact", "click")
DEFAULT_PROFILES = ("adaptive", *EVENT_PROFILES)


def _mode(mode):
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    return MODES.index(mode)


def _engine(sample_rate, profiles, strength, mode, seed, automatic=False):
    rate = operator.index(sample_rate)
    if not 16000 <= rate <= 96000 or rate % 100:
        raise ValueError("use a rate from 16000 to 96000 Hz with integral 10 ms frames")
    if not math.isfinite(strength) or not 0 <= strength <= 1:
        raise ValueError("strength must be between 0 and 1")
    if isinstance(profiles, str):
        profiles = profiles.split(",")
    bits = 0
    for name in profiles:
        if name == "events":
            bits |= sum(1 << PROFILES.index(p) for p in EVENT_PROFILES)
            continue
        if name not in PROFILES:
            raise ValueError(f"unknown profile {name!r}, choose from {PROFILES}")
        bits |= 1 << PROFILES.index(name)
    if not bits:
        raise ValueError("select at least one profile")
    seed = secrets.randbits(64) if seed is None else operator.index(seed)
    if not 0 <= seed < 2**64:
        raise ValueError("seed must be an unsigned 64-bit integer")
    return _native.Engine(rate, bits, strength, _mode(mode), seed, automatic)


class NoiseGenerator:
    """Continuous procedural noise. Reuse an instance to preserve filter state."""

    def __init__(
        self,
        profile: str = "adaptive",
        sample_rate: int = 48000,
        strength: float = 0.6,
        *,
        seed: int | None = None,
    ):
        self._dsp = _engine(sample_rate, profile, strength, "balanced", seed)
        self.sample_rate = sample_rate

    def generate(self, frames: int) -> np.ndarray:
        """Return exactly frames mono float32 samples."""
        frames = operator.index(frames)
        if frames < 0:
            raise ValueError("frames must be nonnegative")
        return self._dsp.generate(frames)


class PrivacyFilter:
    """One local stream. Balanced masking is best effort. Strict replaces speech too."""

    def __init__(
        self,
        sample_rate: int = 48000,
        mode: str = "balanced",
        profiles: Iterable[str] | str = DEFAULT_PROFILES,
        strength: float = 0.6,
        *,
        seed: int | None = None,
        automatic: bool = False,
    ):
        self._dsp = _engine(sample_rate, profiles, strength, mode, seed, automatic)
        self.sample_rate = sample_rate

    def process(self, audio_frame) -> np.ndarray:
        """Downmix normalized float PCM (frames, channels) or (frames,) to mono."""
        data = np.asarray(audio_frame)
        if data.dtype.kind != "f":
            raise TypeError("expected floating-point audio normalized to [-1, 1]")
        return self._dsp.process(
            np.require(data, dtype=np.float32, requirements=["C", "A"])
        )

    def set_mode(self, mode: str) -> None:
        """Change the mode starting with the next processing call."""
        self._dsp.mode = _mode(mode)

    @property
    def mode(self) -> str:
        return MODES[self._dsp.mode]

    @property
    def active(self) -> bool:
        """Whether masking was active at the end of the last processed buffer."""
        return self._dsp.active
