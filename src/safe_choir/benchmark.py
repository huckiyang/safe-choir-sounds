"""Offline throughput of the public interface, excluding hardware latency."""

import time

import numpy as np

from . import PrivacyFilter, _native


def benchmark(seconds=10, **options):
    if not np.isfinite(seconds) or not 0.1 <= seconds <= 86400:
        raise ValueError("use between 0.1 and 86400 seconds of simulated audio")
    guard = PrivacyFilter(seed=82, **options)
    frames = np.random.default_rng(92).normal(0, 0.04, (100, 480)).astype("f")
    for frame in frames:
        guard.process(frame)
    times = np.empty(round(seconds * 100), dtype="f8")
    peak = 0.0
    started = time.process_time()
    for i in range(len(times)):
        frame = frames[i % len(frames)]
        before = time.perf_counter_ns()
        out = guard.process(frame)
        times[i] = (time.perf_counter_ns() - before) / 1e6
        if not np.isfinite(out).all():
            raise RuntimeError("nonfinite DSP output")
        peak = max(peak, float(np.max(np.abs(out))))
    cpu = time.process_time() - started
    return {
        "simulated_seconds": len(times) / 100,
        "frame_ms": 10,
        "p50_ms": float(np.median(times)),
        "p99_ms": float(np.percentile(times, 99)),
        "max_ms": float(times.max()),
        "calls_over_10ms": int((times >= 10).sum()),
        "cpu_percent_of_one_core_including_checks": cpu / len(times) * 10000,
        "engine_state_bytes": _native.engine_bytes,
        "peak": peak,
    }
