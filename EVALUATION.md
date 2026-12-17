# Evaluation of Safe Choir 0.3.0

These tests measure a specific set of audio signals and classifiers. They cannot establish that an AI assistant will fail to infer an activity. The receiving app, screen, camera and other microphones are outside this test.

## Speech enhancement check

In a local stress test of the 0.3.0 engine, four synthetic English commands were mixed with 49 short, real background excerpts. Each excerpt lasted 200 ms. A matcher knew the exact four candidate waveforms and their timing. It selected the one with the largest inner product with the received audio. Random guessing averages 12.25 correct.

After processing by [NVIDIA RE-USE](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-RE-USE), the matcher identified 31 excerpts with masking off, 30 with Balanced at strength 0.6 and 31 at strength 1.0. Whisper Tiny word error rates on the 36 spoken words were 11.1%, 30.6% and 33.3% respectively. The short test used a CPU implementation of the model's state-space layers. The small differences in retrieval do not establish resistance to enhancement. The evaluation did not directly test GPT-6.3 Astra.

For sensitive material, select Strict before the activity starts. A first impulse passed through unchanged under automatic masking at 16, 44.1, 48 and 96 kHz in a separate synthetic test. File processing can use `--strict-window START:END` to replace exact intervals.

### Second speech source

We repeated the four-choice test with four three-second segments of [MiniMax Speech 2.8 public examples](https://www.minimax.io/news/minimax-speech-28). The background snippets were 20 dB below speech RMS. Each row used the same 60 intervals. Random guessing averages 15 correct. Lower counts indicate fewer successful matches.

| Mode | Before enhancement | After RE-USE |
| --- | ---: | ---: |
| Off | 50/60 | 36/60 |
| Balanced, 0.6 | 49/60 | 37/60 |
| Event profiles, 0.6 | 49/60 | 37/60 |
| Strict | 17/60 | 15/60 |

Neither additive mix showed a consistent advantage here. Strict removed speech as well. For each mixture we verified that replacing the entire input with silence and using the same random seed produced identical Strict samples. The forced-choice matcher can still make correct guesses. This small experiment measures retrieval of known waveforms. The public demo includes only the counts and uses separate synthetic audio for listening.

## Event information

Run `python scripts/event_eval.py --test-seed 9217 --transport` from the checkout with the package installed. Omitting `--transport` skips the FFmpeg check.

The synthetic source uses four equally frequent classes with independent waveforms for typing, writing, impacts and clicks. Each half-second slot contains one event. The training set contains 128 slots. The reported test uses 256 new slots after development. A nearest-centroid classifier and a nearest-neighbor classifier train separately on each version of the signal, using averaged and peak log-band features. Chance classification accuracy is 25%. A third probe predicts one onset per slot from spectral flux. A hit is within 20 ms of the reference. With one prediction and one reference per slot, the hit fraction equals F1.

Lower values indicate less recoverable information for these probes. Additive baselines use the same aggregate residual RMS as balanced. Automatic mode and strict replacement are evaluated as delivered. All columns are percentages.

| Signal | Centroid accuracy | Nearest-neighbor accuracy | Onset F1 |
| --- | ---: | ---: | ---: |
| Clean | 83.20 | 100.00 | 98.83 |
| White noise | 77.73 | 88.28 | 75.78 |
| Pink noise | 79.30 | 85.16 | 83.98 |
| Adaptive noise | 72.27 | 76.95 | 76.17 |
| Synthetic events only | 41.02 | 44.53 | 30.47 |
| Balanced | 46.88 | 46.09 | 33.59 |
| Automatic | 45.31 | 45.31 | 34.77 |
| Strict | 28.91 | 30.47 | 9.38 |
| Clean after transport | 84.38 | 100.00 | 95.31 |
| Balanced after transport | 44.92 | 41.02 | 30.47 |
| Strict after transport | 26.17 | 26.56 | 12.11 |

Transport applies FFmpeg spectral denoising, dynamic normalization and 32 kbit/s Opus encoding and decoding. The script calibrates delay with an independent probe before scoring. This is a stress test, not a reproduction of any particular calling application.

Balanced reduced above-chance classification accuracy and onset F1 by more than half on this split. Substantial information remains. The event-only mix scored better on several measures. Automatic mode received a dense stream and can stay enabled across adjacent slots. The test does not measure isolated first-event capture. Strict mode is tested separately for sample independence by comparing output from unrelated inputs with identical seeds. Its nonzero scores illustrate chance matches.

### Local recordings

For labeled evaluation use `python scripts/event_eval.py --recorded train.csv test.csv --transport`. Use only consented, non-sensitive recordings and separate sessions and devices between splits. Each CSV needs one row per mono or multichannel 48 kHz, half-second WAV, with exactly one annotated event. Each split must contain all four classes. Paths are relative to the CSV.

```csv
path,class,onset_seconds
samples/key.wav,typing,0.10
samples/pen.wav,writing,0.13
samples/cup.wav,impact,0.21
samples/button.wav,click,0.18
```

A labeled real-world dataset and direct tests against production assistants remain outstanding. The synthetic classifiers do not measure key identity, handwritten text reconstruction or object trajectories.

## Speech intelligibility

The development set contains eight synthetic English commands and the second set contains twelve different commands. eSpeak NG generated both sets using two English voices. The overlap condition mixes in short, periodic broadband impulses. The table gives word error rate in percent. Lower is better.

| Commands and model | Original | Balanced | With impulses | Impulses and balanced |
| --- | ---: | ---: | ---: | ---: |
| 8, Whisper Tiny | 3.08 | 9.23 | 3.08 | 12.31 |
| 8, Whisper Small English | 0.00 | 0.00 | 0.00 | 1.54 |
| 12, Whisper Tiny | 21.43 | 22.62 | 28.57 | 22.62 |
| 12, Whisper Small English | 7.14 | 8.33 | 7.14 | 7.14 |

The five percentage point increase target was missed on Whisper Tiny in both eight-command conditions. Results on these small synthetic sets may differ substantially from everyday speech. Speech-sensitive gain reduction can also leave events audible during conversation.

To reproduce, install the evaluation extra and supply local Hugging Face model directories for Whisper Tiny and Whisper Small English. The scripts use local weights only. The run used PyTorch 2.11.0, Transformers 5.6.2, eSpeak NG loader 0.2.4, SciPy 1.17.1 and jiwer 4.0.0.

```sh
uv pip install '.[speech-eval]'
python scripts/speech_eval.py /path/to/whisper-tiny /path/to/whisper-small.en
python scripts/speech_eval.py --holdout /path/to/whisper-tiny /path/to/whisper-small.en
```

## Performance and routing

A local Apple Silicon run of `safe-choir benchmark --seconds 3600` with CPython 3.12 processed 360,000 simulated 10 ms frames. Median processing time was 0.0067 ms, p99 was 0.0088 ms, and no call reached 10 ms. Estimated CPU time including the checks was 0.088% of one core per audio second. Native engine state was 544 bytes. This excludes Python runtime, buffers and driver memory.

The benchmark runs as fast as possible offline. A separate test invokes the native callback directly and checks channel duplication, mode switches and silencing on simulated faults. There were no visible devices in the build environment. End-to-end latency, an uninterrupted hour of actual recording, virtual microphone routing and app-specific fallback behavior remain unverified.

Before using live mode, run a harmless local loopback test with strict mode and verify that no spoken phrase arrives. Check the physical mic and virtual sink separately, verify mode transitions, then check for device faults over an hour and measure round-trip delay. Repeat after changing hardware, sample rate or receiving application. Keep the receiver muted until the route is confirmed.
