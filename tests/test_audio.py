import numpy as np
import pytest

from safe_choir import NoiseGenerator, PrivacyFilter, PROFILES


@pytest.mark.parametrize("rate", [16000, 44100, 48000, 96000])
@pytest.mark.parametrize("profile", [*PROFILES, "typing,writing,impact,click,adaptive"])
def test_continuous_noise(profile, rate):
    def make():
        return NoiseGenerator(profile, rate, seed=112)

    gen = make()
    out = np.concatenate([gen.generate(n) for n in (33, 1, 0, rate - 34)])
    np.testing.assert_array_equal(out, make().generate(rate))
    assert out.dtype == np.float32
    assert np.max(np.abs(out)) <= 1
    assert 1e-4 < out.std() < 0.25


@pytest.mark.parametrize("mode", ["balanced", "strict", "off"])
@pytest.mark.parametrize("automatic", [False, True])
def test_playback_chunk_sizes(mode, automatic):
    x = np.random.default_rng(42).normal(0, 0.08, (44101, 2)).astype("f")
    params = dict(sample_rate=44100, seed=43, mode=mode, automatic=automatic)
    expected = PrivacyFilter(**params).process(x)
    f = PrivacyFilter(**params)
    actual = np.concatenate([f.process(part) for part in np.array_split(x, 129)])
    np.testing.assert_array_equal(actual, expected)
    assert np.isfinite(actual).all()
    assert actual.shape == (len(x),)


def test_modes_and_strict_isolation():
    # Different signal histories, stereo inputs, automatic states and levels
    # must all lead to the same replacement signal with a test seed.
    x = np.random.default_rng(10).normal(0, 0.2, 20000).astype("f")
    a = PrivacyFilter(seed=10, automatic=True)
    b = PrivacyFilter(seed=10, profiles="pink", strength=0)
    a.process(x)
    b.process(x[:123])
    a.set_mode("strict")
    b.set_mode("strict")
    sa = a.process(x)
    sb = b.process(np.zeros((len(x), 2), "f"))
    np.testing.assert_array_equal(sa, sb)
    assert 0 < sa.std() < 0.02 and a.active
    assert not np.array_equal(sa, a.process(x))
    a.set_mode("off")
    np.testing.assert_array_equal(a.process(x), x)
    assert not a.active
    a.set_mode("balanced")
    assert a.mode == "balanced"
    assert np.any(a.process(x) != x)


def test_downmix_before_masking():
    x = np.linspace(-1, 1, 4000, dtype="f")
    stereo = np.array([x, -x]).T
    np.testing.assert_array_equal(
        PrivacyFilter(seed=2).process(stereo), PrivacyFilter(seed=2).process(x * 0)
    )
    np.testing.assert_array_equal(PrivacyFilter(mode="off").process(stereo), x * 0)


def test_saturation_and_invalid_samples():
    x = np.tile([np.nan, np.inf, -np.inf, 1.0, -1.0, 1e9], 10000)
    out = PrivacyFilter(strength=1).process(x)
    assert np.isfinite(out).all()
    assert np.max(np.abs(out)) <= 1
    assert np.all(PrivacyFilter(mode="off").process(x[:3]) == 0)


def test_opt_in_gate():
    f = PrivacyFilter(seed=9, automatic=True)
    assert not np.any(f.process(np.zeros(4800)))
    x = np.zeros(480)
    x[32] = 1
    f.process(x)
    assert np.any(f.process(np.zeros(480))) and f.active
    f.process(np.zeros(48000))
    assert not f.active


@pytest.mark.parametrize(
    "options",
    [
        {"profiles": []},
        {"profiles": "invalid"},
        {"sample_rate": 8000},
        {"strength": np.nan},
        {"strength": 1.1},
        {"strength": -0.2},
        {"mode": "bad"},
        {"seed": -2},
        {"seed": 2**64},
    ],
)
def test_bad_options(options):
    with pytest.raises(ValueError):
        PrivacyFilter(**options)


def test_invalid_audio():
    with pytest.raises(TypeError):
        PrivacyFilter().process(np.array([1, 2], dtype="i2"))
    for data in [np.zeros((2, 0)), np.zeros((2, 2, 2)), np.zeros(())]:
        with pytest.raises(ValueError):
            PrivacyFilter().process(data)
    with pytest.raises(ValueError):
        NoiseGenerator().generate(-1)
