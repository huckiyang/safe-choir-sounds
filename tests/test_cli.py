import json

import numpy as np
import pytest
import soundfile as sf

from safe_choir.cli import main


def test_generate_and_protect(tmp_path):
    p = str(tmp_path / "noise.wav")
    main(["generate", p, "--profile", "typing,click", "--seconds", ".5"])
    meta = sf.info(p)
    assert (meta.frames, meta.channels, meta.samplerate) == (24000, 1, 48000)
    with pytest.raises(SystemExit):
        main(["protect", p, p])
    assert sf.info(p).frames == 24000


def test_stereo_offline(tmp_path):
    src = str(tmp_path / "in.wav")
    dest = str(tmp_path / "out.wav")
    x = np.random.default_rng(42).normal(0, 0.1, (24001, 2))
    sf.write(src, x, 44100, subtype="FLOAT")
    main(["protect", src, dest, "--mode", "off"])
    y, rate = sf.read(dest)
    assert rate == 44100
    np.testing.assert_allclose(y, x.mean(axis=1), atol=2e-7)


def test_cli_benchmark(capsys):
    main(["benchmark", "--seconds", ".2"])
    d = json.loads(capsys.readouterr().out)
    assert d["simulated_seconds"] == 0.2
    assert 0 < d["peak"] <= 1
    assert d["engine_state_bytes"] < 20000000
