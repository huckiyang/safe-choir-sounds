"""Optional PortAudio bridge. Python manages the stream, C++ renders it."""

import select
import sys
import time
import weakref

from . import DEFAULT_PROFILES, _engine, _mode, _native


def _backend():
    try:
        import sounddevice as sd
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "live audio requires safe-choir-sounds[live] and PortAudio"
        ) from exc
    return sd


def devices():
    """Return PortAudio's device inventory without starting capture."""
    return _backend().query_devices()


def _resolve(devices, selector, direction):
    matches = [
        i
        for i, d in enumerate(devices)
        if str(i) == str(selector) or d["name"].casefold() == str(selector).casefold()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"no unique {direction} device {selector!r}, run safe-choir devices"
        )
    idx = matches[0]
    required = 2 if direction == "output" else 1
    if devices[idx][f"max_{direction}_channels"] < required:
        raise ValueError(f"device {idx} needs {required} {direction} channel(s)")
    return idx


def _close(stream, engine):
    # Hold a strong reference to the C++ state until the callback has stopped.
    stream.close(ignore_errors=False)


class LiveStream:
    """Context-managed 48 kHz mono capture to dual-mono virtual device."""

    def __init__(
        self,
        *,
        input_device=None,
        output_device="BlackHole 2ch",
        mode="balanced",
        profiles=DEFAULT_PROFILES,
        strength=0.6,
        automatic=False,
    ):
        self._dsp = _engine(48000, profiles, strength, mode, None, automatic)
        self._stream = None
        self.input_device = input_device
        self.output_device = output_device

    def __enter__(self):
        if self._stream is not None:
            raise RuntimeError("stream already open")
        sd = _backend()
        inventory = sd.query_devices()
        sink = _resolve(inventory, self.output_device, "output")
        source = (
            self.input_device if self.input_device is not None else sd.default.device[0]
        )
        source = _resolve(inventory, source, "input")
        if source == sink:
            raise ValueError("feedback loop, select a separate physical --input device")
        if not inventory[sink]["max_input_channels"]:
            raise ValueError("output must be a loopback device with input channels")
        self.route = (inventory[source]["name"], inventory[sink]["name"])
        # _StreamBase accepts a raw PortAudio callback. No Python buffer, lock
        # or GIL acquisition is needed in the real-time thread.
        stream = sd._StreamBase(
            kind="duplex",
            device=(source, sink),
            channels=(1, 2),
            samplerate=48000,
            dtype="float32",
            blocksize=480,
            latency="low",
            callback=sd._ffi.cast("PaStreamCallback *", _native.callback),
            userdata=sd._ffi.cast("void *", self._dsp.address),
        )
        self._cleanup = weakref.finalize(self, _close, stream, self._dsp)
        try:
            stream.start()
        except BaseException:
            self._cleanup()
            raise
        self._stream = stream
        return self

    def __exit__(self, *exc):
        self._cleanup()
        self._stream = None

    def set_mode(self, mode):
        self._dsp.mode = _mode(mode)

    @property
    def running(self):
        return self._stream is not None and self._stream.active

    @property
    def faults(self):
        return self._dsp.faults

    @property
    def active(self):
        return self._dsp.active


def run(**options):
    sd = _backend()
    try:
        with LiveStream(**options) as stream:
            print(" → ".join(stream.route), flush=True)
            print("Mode", options.get("mode", "balanced"))
            print(
                "Select this virtual input in the receiving app. Verify it before use."
            )
            print("Enter strict, balanced, off (raw audio), or quit. Ctrl-C stops.")
            faults = 0
            interactive = sys.stdin.isatty()
            while stream.running:
                if stream.faults != faults:
                    faults = stream.faults
                    print(
                        f"Audio I/O faults, {faults} buffers silenced", file=sys.stderr
                    )
                if not interactive:
                    time.sleep(0.1)
                elif select.select([sys.stdin], [], [], 0.1)[0]:
                    line = sys.stdin.readline()
                    if not line or line.strip() == "quit":
                        return
                    try:
                        stream.set_mode(line.strip())
                        print("Mode", line.strip())
                    except ValueError as exc:
                        print(exc, file=sys.stderr)
            raise RuntimeError("audio device stopped, check the receiving app's input")
    except sd.PortAudioError as exc:
        raise RuntimeError(str(exc)) from exc
    except KeyboardInterrupt:
        return
