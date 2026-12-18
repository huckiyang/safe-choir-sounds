# Safe Choir

A local Python and C++17 library for masking incidental sounds in microphone audio. Generate continuous noise, process a file, or route a filtered signal to a virtual microphone. No model, network connection or API key is needed for audio processing.

For duplex voice assistants and other always-listening applications, filter the microphone stream before sending it to the app. See the [example recordings](https://huggingface.co/datasets/huckiyang/safe-choir-examples-test).

**Balanced mode keeps speech audible and can still reveal private activity.** For sensitive intervals, switch to strict before the first event or mute the receiving app. Strict replaces everything, including speech, with low-level pink noise. No mode controls other microphones, screen sharing, camera input or an app that switches back to the physical mic.

## Install

The PyPI distribution is `safe-choir`. After the first release is published, install it with `python -m pip install safe-choir` or `uv add safe-choir`. For microphone support, use `python -m pip install 'safe-choir[live]'` or `uv add 'safe-choir[live]'`. Import it as `safe_choir` in Python.

### Install from source

Use Python 3.10 or later. Building from source needs a C++17 compiler and Python development headers. On macOS, the Xcode command line tools provide the compiler. Install with uv in a new environment.

```sh
git clone https://github.com/huckiyang/safe-choir-sounds.git
cd safe-choir-sounds
uv venv --python 3.12
source .venv/bin/activate
uv pip install '.[live]'
safe-choir benchmark
```

With pip in an activated environment, run `python -m pip install '.[live]'`. For a local project dependency use `uv add /path/to/safe-choir-sounds`. The base install works without live audio. The live extra uses sounddevice and PortAudio.

## Try it without a microphone

Run `safe-choir demo` and open `safe-choir-demo.html` in your browser. The nine-second comparison repeats synthetic taps, pen strokes and impacts through Off, Balanced and Strict. Switch between the default mix and the four event sounds. The HTML works offline and contains only generated audio. Pass a new filename to create another copy.

```sh
safe-choir generate writing.wav --profile writing --seconds 10
safe-choir generate events.wav --profile events --seconds 10
safe-choir protect input.wav masked.wav --profile typing,writing --strength 0.6
safe-choir protect input.wav redacted.wav --mode strict
```

Outputs are new mono 24-bit PCM WAV files. The file filter reads in blocks and preserves the source sample rate and frame count. Use FFmpeg for videos, for example `ffmpeg -n -i input.mp4 -vn -ar 48000 input.wav`. The extracted WAV contains the original audio. Only share a processed track, and consider what the video itself reveals.

## Replace sensitive parts of a file

Use the times from your source recording, in seconds. In this example, Strict replaces the sound from 2.5 to 4 seconds and again from 6 to 8.5 seconds. The rest passes through as mono audio. Leave out `--mode off` to apply Balanced elsewhere.

```sh
safe-choir protect input.wav private.wav --mode off --strict-window 2.5:4 --strict-window 6:8.5
```

```python
from safe_choir.files import protect

protect("input.wav", "private.wav", mode="off", strict_windows=[(2.5, 4), (6, 8.5)])
```

The CLI and Python examples are alternatives. Choose a new output file each time. The filter rounds starts down and ends up to sample boundaries, merges overlapping windows and rejects times beyond the recording. The end sample is excluded. Select a margin around sensitive sounds to cover their start and any echoes.

`--profile events` is shorthand for `typing,writing,impact,click`. It changes the additive mask in Balanced. It cannot guarantee that an activity stays private after speech enhancement. Strict always replaces the complete signal inside the specified windows.

## Python API

```python
import numpy as np
from safe_choir import NoiseGenerator, PrivacyFilter

guard = PrivacyFilter(
    sample_rate=48000, mode="balanced",
    profiles=["typing", "writing", "impact"], strength=0.6,
)
frame = np.zeros(480, dtype=np.float32)  # replace with one microphone block
masked = guard.process(frame)
guard.set_mode("strict")
redacted = guard.process(frame)
guard.set_mode("off")  # unmasked passthrough

generator = NoiseGenerator(profile="writing", sample_rate=48000)
noise = generator.generate(480)
```

Reuse one instance per stream. Supply normalized floating-point samples in `[-1, 1]` with shape `(frames,)` or `(frames, channels)`. The output is a new mono float32 array. Channels are averaged before adding noise. Invalid samples become zero and out-of-range values are clipped. Rates from 16 to 96 kHz with an integer number of samples in 10 ms are supported, including 44.1 kHz. Arbitrary block sizes preserve generator state. Processing has no lookahead.

| Mode | Output |
| --- | --- |
| `balanced` | Continuous additive mask with slow spectral adaptation, reduced masking during estimated speech and a soft limiter |
| `strict` | Independent comfort noise with no contribution from input samples, even at strength zero |
| `off` | Unmasked mono signal |

The default mix combines `adaptive`, `typing`, `writing`, `impact` and `click`. Select one or more with a comma-separated `--profile`. The generator also supports `white`, `pink` and `band` as baselines. Its standalone adaptive profile uses a fixed spectral shape because it has no microphone input. Strength scales the mask from 0 to 1. It is not a privacy score. Use fixed seeds only in tests. Reusing seeds can make noise predictable.

The C++ engine synthesizes randomized decaying resonances and friction. It updates three frequency bands every 10 ms. Synthetic event timing is independent of real onsets. The speech heuristic can also reduce the mask for non-speech sounds.

**Experimental switching** is available with `automatic=True` or `--auto`. In balanced mode it listens locally for transients and sustained high-frequency friction, keeps the mask on for about 550 ms after a trigger and fades out over 100 ms. It can miss events, activate on unrelated sounds, leak the beginning of a sound and reveal activity through switching. It does not read keypresses or app contents. Prefer continuous masking or manual strict mode for sensitive use.

## Hear a timed switch

This example uses synthetic input. The first and last two seconds pass through, the next two seconds use balanced masking, and seconds four through six use strict replacement. The 10 ms block size matches the live bridge.

```python
import numpy as np
import soundfile as sf
from safe_choir import NoiseGenerator, PrivacyFilter

source = NoiseGenerator(profile="typing")
guard = PrivacyFilter(mode="off", profiles=["typing", "writing"])
changes = {200: "balanced", 400: "strict", 600: "off"}
blocks = []
for i in range(800):
    if i in changes:
        guard.set_mode(changes[i])
    blocks.append(guard.process(source.generate(480)))

with sf.SoundFile("timed.wav", "x", 48000, 1, subtype="PCM_24") as wav:
    wav.write(np.concatenate(blocks))
```

## macOS live routing

1. Install [BlackHole 2ch](https://github.com/ExistentialAudio/BlackHole) separately. Configure the microphone and the virtual device for 48 kHz. Keep regular speaker output separate.
2. Run `safe-choir devices` and note the physical mic index. Start with `safe-choir live --input 1 --output "BlackHole 2ch" --mode strict`, substituting your actual mic index. Grant microphone permission to the host terminal if prompted.
3. Select BlackHole as the **input** in the receiving application. Test locally with a harmless phrase. In strict mode only quiet noise should arrive. Confirm that switching to balanced makes the phrase audible. Check again after reconnects and app restarts.
4. Type `balanced`, `strict` or `off` and press Return in the running terminal. Changes take effect at the next callback. Already queued audio cannot be recalled. Mute or disconnect the receiver before `quit` or Ctrl-C.

The live bridge sends the same mono audio to both virtual channels. Missing or ambiguous devices stop setup. Input or output overflows and underflows silence the affected callback. The bridge never selects a replacement device. A receiving app may independently change its input. If you cannot verify the input, leave that app muted. End-to-end routing with live devices and specific AI assistants remains unverified.

Host applications can use `with safe_choir.live.LiveStream(input_device=1) as stream:` after importing the submodule. Use `stream.set_mode("strict")` from the control thread, and monitor `stream.running`, `stream.active` and `stream.faults`. A native callback owns DSP state and avoids Python, file access, locks and heap allocations while rendering. The live path does not record audio or send telemetry.

## Development

```sh
uv pip install -e '.[test]'
python -m pytest
safe-choir benchmark --seconds 3600
python scripts/event_eval.py --test-seed 9217 --transport
uv build
```

Reinstall after changing C++. The optional transport benchmark needs FFmpeg with libopus. See [evaluation methods and results](EVALUATION.md) for reproduction, limitations and the labeled recording format. The synthetic benchmarks run without private recordings.

MIT licensed. The project is experimental and unaffiliated with AI model providers.
