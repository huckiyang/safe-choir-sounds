"""Compare leakage from deterministic synthetic events or labeled local recordings."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np
import soundfile as sf

from safe_choir import PrivacyFilter


RATE = 48000
SLOT = RATE // 2
CLASSES = ("typing", "writing", "impact", "click")


def synthetic(seed, per_class):
    """Independent source model. Each half-second window has one known onset."""
    rng = np.random.default_rng(seed)
    labels = rng.permutation(np.repeat(np.arange(len(CLASSES)), per_class))
    starts = rng.integers(2400, 14400, len(labels))
    x = rng.normal(0, 0.0005, (len(labels), SLOT))
    t = np.arange(8640) / RATE
    for row, label, start in zip(x, labels, starts):
        if label == 1:  # irregular broadband friction
            wave = np.diff(rng.normal(size=len(t) + 1)) * (0.5 + 0.4 * np.sin(102 * t))
        else:
            hz = (2000, 0, 580, 5100)[label] * rng.uniform(0.72, 1.28)
            decay = (0.008, 0, 0.028, 0.003)[label]
            wave = (
                np.sin(2 * np.pi * hz * t) + 0.55 * rng.normal(size=len(t))
            ) * np.exp(-t / decay)
        row[start : start + len(t)] += wave * rng.uniform(0.006, 0.029)
    return x.astype("f"), labels, starts


def recorded(path):
    """Read presegmented, locally consented clips. Split by session before use."""
    rows = []
    with path.open(newline="") as stream:
        for record in csv.DictReader(stream):
            x, rate = sf.read(
                path.parent / record["path"], dtype="float32", always_2d=True
            )
            onset = round(float(record["onset_seconds"]) * RATE)
            if rate != RATE or len(x) != SLOT or not 0 <= onset < SLOT:
                raise ValueError(
                    f"expected a 0.5 s, 48 kHz clip with one valid onset in {path}"
                )
            rows.append((x.mean(axis=1), CLASSES.index(record["class"]), onset))
    if not rows or len(set(row[1] for row in rows)) != len(CLASSES):
        raise ValueError(f"expected all four event classes in {path}")
    return tuple(np.asarray(column) for column in zip(*rows))


def _channel(x):
    """FFmpeg denoising, gain normalization and Opus at 32 kbit/s."""

    def ffmpeg(args, data):
        return subprocess.check_output(
            ["ffmpeg", "-nostdin", "-v", "error", *args], input=data
        )

    compressed = ffmpeg(
        [
            "-f",
            "f32le",
            "-ar",
            str(RATE),
            "-ac",
            "1",
            "-i",
            "-",
            "-af",
            "afftdn=nf=-28,dynaudnorm=f=40:g=5",
            "-c:a",
            "libopus",
            "-b:a",
            "32k",
            "-f",
            "opus",
            "-",
        ],
        x.astype("<f4").tobytes(),
    )
    raw = ffmpeg(
        ["-i", "-", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-"], compressed
    )
    return np.frombuffer(raw, "<f4")


def channel_delay():
    # Measure group delay independently. A delayed clean event must not
    # count as hidden just because FFmpeg buffered the signal.
    probe = np.random.default_rng(515).normal(0, 0.1, RATE)
    decoded = _channel(probe)
    corr = np.fft.irfft(
        np.fft.rfft(decoded, RATE * 2) * np.conj(np.fft.rfft(probe, RATE * 2))
    )
    delay = int(corr.argmax())
    if delay > RATE // 4:
        raise RuntimeError("could not calibrate channel delay")
    return delay


def transport(x, delay):
    padded = np.pad(x.ravel(), (0, RATE // 4))
    decoded = _channel(padded)
    return decoded[delay : delay + x.size].reshape(x.shape)


def variants(x, seed):
    flat = x.ravel()

    def filtered(**kwargs):
        return PrivacyFilter(seed=seed, **kwargs).process(flat).reshape(x.shape)

    balanced = filtered()
    delta = (balanced - x).std()
    yield "clean", x
    for name in ("white", "pink", "adaptive", "typing,writing,impact,click"):
        residual = filtered(profiles=name) - x
        scaled = residual * (delta / max(residual.std(), 1e-10))
        yield name, np.clip(x + scaled, -1, 1)
    yield "balanced", balanced
    yield "automatic", filtered(automatic=True)
    yield "strict", filtered(mode="strict")


def features(x):
    # A timing probe chooses the strongest spectral change in each window.
    frame = RATE // 100
    frames = x.reshape(len(x), -1, frame)
    mag = abs(np.fft.rfft(frames * np.hanning(frame), axis=-1))[:, :, 1:]
    flux = np.maximum(0, np.diff(mag, axis=1, prepend=mag[:, :1])).sum(axis=2)
    times = (flux.argmax(axis=1) + 0.5) * frame
    bands = np.log(1e-6 + mag.reshape(len(x), -1, 24, 10).mean(axis=-1))
    return np.concatenate([bands.mean(axis=1), bands.max(axis=1)], axis=1), times


def evaluate(train, test, channel):
    train_x, train_labels, _ = train
    test_x, test_labels, starts = test
    delay = channel_delay() if channel else 0
    for (name, a), (_, b) in zip(variants(train_x, 345), variants(test_x, 723)):
        if channel:
            a, b = transport(a, delay), transport(b, delay)
        train_features, _ = features(a)
        test_features, onsets = features(b)
        scale = np.maximum(train_features.std(axis=0), 0.001)
        centers = np.array(
            [
                train_features[train_labels == i].mean(axis=0)
                for i in range(len(CLASSES))
            ]
        )

        def score(ref, labels):
            distances = np.sum(
                ((test_features[:, None] - ref[None]) / scale) ** 2, axis=2
            )
            predicted = labels[distances.argmin(axis=1)]
            return round(
                float(
                    np.mean(
                        [
                            (predicted[test_labels == i] == i).mean()
                            for i in range(len(CLASSES))
                        ]
                    )
                ),
                4,
            )

        # One prediction and one reference per slot, so F1 equals the hit fraction.
        print(
            json.dumps(
                dict(
                    profile=name,
                    transport=channel,
                    centroid=score(centers, np.arange(len(CLASSES))),
                    nearest=score(train_features, train_labels),
                    onset_f1=round(
                        float(np.mean(abs(onsets - starts) <= 0.02 * RATE)), 4
                    ),
                )
            )
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--transport", action="store_true", help="also test denoising, gain, Opus"
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument(
        "--recorded", nargs=2, type=Path, metavar=("TRAIN_CSV", "TEST_CSV")
    )
    source.add_argument(
        "--test-seed", type=int, help="evaluate 256 new synthetic examples"
    )
    args = parser.parse_args()
    if args.recorded:
        train, test = map(recorded, args.recorded)
    else:
        train = synthetic(414, 32)
        if args.test_seed == 414:
            parser.error("training seed cannot be used for testing")
        test = (
            synthetic(args.test_seed, 64)
            if args.test_seed is not None
            else synthetic(713, 48)
        )
    evaluate(train, test, False)
    if args.transport:
        evaluate(train, test, True)
