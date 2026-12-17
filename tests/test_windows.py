from base64 import b64decode
from io import BytesIO
import json
import re

import numpy as np
import pytest
import soundfile as sf

from safe_choir import EVENT_PROFILES, NoiseGenerator, PrivacyFilter
from safe_choir.cli import main
from safe_choir.files import protect


def test_event_alias():
    def signal(p):
        return NoiseGenerator(p, seed=82).generate(24000)

    np.testing.assert_array_equal(signal("events"), signal(",".join(EVENT_PROFILES)))


def test_cli_bounds_and_merging(tmp_path):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    samples = np.full(44100, 0.25, dtype="f")
    sf.write(src, samples, 44100)
    main(
        [
            "protect",
            str(src),
            str(dst),
            "--mode",
            "off",
            "--strict-window",
            ".75:1",
            "--strict-window",
            "0.1:0.21",
            "--strict-window",
            "0.00001:0.2",
            "--strict-window",
            ".21:.22001",
        ]
    )
    y, rate = sf.read(dst)
    assert rate == 44100 and len(y) == len(samples)
    # [0.00001,0.22001) spans samples 0 through 9702 inclusively.
    np.testing.assert_array_equal(y[9703:33075], samples[9703:33075])
    assert np.max(abs(y[:9703])) < 0.1 and np.max(abs(y[33075:])) < 0.1


@pytest.mark.parametrize(
    "text", ["x", "0.2:0.2", "-.1:1", "0:1.1", "0.3:0.1", "nan:.8", "1:inf", "0:0:1"]
)
def test_invalid_range_never_starts_output(tmp_path, text):
    src, dst = tmp_path / "in.wav", tmp_path / "out.wav"
    sf.write(src, np.zeros(16000), 16000)
    with pytest.raises(SystemExit):
        main(["protect", str(src), str(dst), "--strict-window=" + text])
    assert not dst.exists()


def test_no_information_in_strict_or_subsequent_audio(tmp_path):
    x = np.random.default_rng(42).normal(0, 0.01, (48000, 2)).astype("f")
    copies = []
    for i, level in enumerate([0.8, -0.25]):
        x[5760:26880] = level
        src, dst = tmp_path / f"{i}.wav", tmp_path / f"{i}-out.wav"
        sf.write(src, x, 48000, subtype="FLOAT")
        protect(src, dst, seed=81, strict_windows=[(0.12, 0.56)])
        copies.append(sf.read(dst)[0])
    np.testing.assert_array_equal(*copies)
    guard = PrivacyFilter(seed=81)
    pieces = []
    for mode, block in [
        ("balanced", x[:5760]),
        ("strict", x[5760:26880]),
        ("balanced", x[26880:]),
    ]:
        guard.set_mode(mode)
        pieces.append(guard.process(block))
    np.testing.assert_allclose(copies[1], np.concatenate(pieces), atol=2e-7)


def test_demo_is_standalone_and_same_source(tmp_path):
    path = tmp_path / "example.html"
    main(["demo", str(path)])
    text = path.read_text()
    assert "getUserMedia" not in text and "https://" not in text
    data = json.loads(re.search(r'id="tracks">(.*?)</script>', text).group(1))
    waves = []
    for name in ("balanced", "events"):
        wav = BytesIO(b64decode(data[name]["wav"]))
        samples, rate = sf.read(wav)
        assert rate == 24000 and samples.size == rate * 9
        waves.append(samples.reshape(3, -1))
    a, b = waves
    np.testing.assert_array_equal(a[0], b[0])
    np.testing.assert_array_equal(a[2], b[2])
    assert not np.array_equal(a[1], b[1])
    assert not np.array_equal(a[0], a[1])
    with pytest.raises(SystemExit):
        main(["demo", str(path)])
    assert path.read_text() == text
