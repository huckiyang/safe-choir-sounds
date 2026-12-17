from types import SimpleNamespace

import numpy as np
import pytest

from safe_choir import PrivacyFilter, _native, live


def test_native_callback():
    ffi = pytest.importorskip("cffi").FFI()
    callback = ffi.cast(
        "int(*)(void *,void *,unsigned long,void *,unsigned long,void *)",
        _native.callback,
    )
    f = PrivacyFilter(seed=18)
    ref = PrivacyFilter(seed=18)
    context = ffi.cast("void *", f._dsp.address)
    for i, mode in enumerate(["balanced", "strict", "off", "balanced"]):
        f.set_mode(mode)
        ref.set_mode(mode)
        x = np.linspace(-0.8, 0.8, 193 + i * 480, dtype="f")
        out = np.full((len(x), 2), np.nan, dtype="f")
        assert (
            callback(
                ffi.from_buffer(x), ffi.from_buffer(out), len(x), ffi.NULL, 0, context
            )
            == 0
        )
        np.testing.assert_array_equal(out[:, 0], ref.process(x))
        np.testing.assert_array_equal(out[:, 1], out[:, 0])
        for flags, input_ptr in [(1, ffi.from_buffer(x)), (0, ffi.NULL)]:
            out.fill(np.nan)
            callback(input_ptr, ffi.from_buffer(out), len(x), ffi.NULL, flags, context)
            assert not np.any(out)
    assert f._dsp.faults == 8


def test_devices_and_mode_switch(monkeypatch):
    inventory = [
        dict(name="Mic", max_input_channels=1, max_output_channels=0),
        dict(name="BlackHole 2ch", max_input_channels=2, max_output_channels=2),
        dict(name="Speakers", max_input_channels=0, max_output_channels=2),
    ]
    calls = []

    def open_stream(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(
            start=lambda: None,
            active=True,
            close=lambda **kwargs: calls.append("closed"),
        )

    sd = SimpleNamespace(
        default=SimpleNamespace(device=[0, 2]),
        query_devices=lambda: inventory,
        _StreamBase=open_stream,
        _ffi=SimpleNamespace(cast=lambda _, address: address),
    )
    monkeypatch.setattr(live, "_backend", lambda: sd)
    for options in [
        dict(output_device="none"),
        dict(input_device=1),
        dict(output_device="Speakers"),
    ]:
        with pytest.raises(ValueError):
            with live.LiveStream(**options):
                pytest.fail("invalid routing was accepted")
    assert not calls
    with live.LiveStream() as stream:
        assert stream.running
        stream.set_mode("strict")
        assert stream._dsp.mode == 2
        assert calls[0]["device"] == (0, 1)
        assert calls[0]["channels"] == (1, 2)
        assert calls[0]["callback"] == _native.callback
    assert calls[-1] == "closed"
    assert not stream.running
