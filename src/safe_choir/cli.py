"""Command-line entry point."""

import argparse
import json
import sys

from . import DEFAULT_PROFILES, MODES, PROFILES


def _options(parser):
    parser.add_argument(
        "--mode",
        choices=MODES,
        default="balanced",
        help="strict replaces speech too, off passes microphone audio",
    )
    parser.add_argument(
        "--profile",
        dest="profiles",
        default=",".join(DEFAULT_PROFILES),
        help="comma-separated profiles from " + ", ".join(PROFILES),
    )
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument(
        "--auto",
        dest="automatic",
        action="store_true",
        help="experimental balanced gating, may expose events and their onset",
    )


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="safe-choir", description="Local microphone masking"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("devices", help="list PortAudio devices")
    live = commands.add_parser("live", help="send to a virtual microphone")
    _options(live)
    live.add_argument("--input", dest="input_device", help="physical mic name or index")
    live.add_argument(
        "--output",
        dest="output_device",
        default="BlackHole 2ch",
        help="loopback device name or index",
    )
    protect = commands.add_parser("protect", help="process audio into a new mono WAV")
    _options(protect)
    protect.add_argument("source")
    protect.add_argument("output")
    generate = commands.add_parser("generate", help="synthesize a standalone noise WAV")
    generate.add_argument("output")
    generate.add_argument("--profile", default="adaptive")
    generate.add_argument("--seconds", type=float, default=10)
    generate.add_argument("--sample-rate", type=int, default=48000)
    generate.add_argument("--strength", type=float, default=0.6)
    bench = commands.add_parser("benchmark", help="time offline 10 ms processing calls")
    bench.add_argument("--seconds", type=float, default=10, help="duration to simulate")
    _options(bench)

    options = vars(parser.parse_args(argv))
    command = options.pop("command")
    if command in ("live", "protect"):
        if options["mode"] == "off" or (
            options["mode"] == "balanced" and options["strength"] == 0
        ):
            print("Warning, unmasked audio enabled.", file=sys.stderr)
        elif options["automatic"] and options["mode"] == "balanced":
            print(
                "Experimental gating may miss events and expose first sounds.",
                file=sys.stderr,
            )
    try:
        if command in ("protect", "generate"):
            from . import files

            getattr(files, command)(**options)
        elif command == "benchmark":
            from .benchmark import benchmark

            print(json.dumps(benchmark(**options), indent=2))
        elif command == "devices":
            from .live import devices

            print(devices() or "No audio devices visible.")
        else:
            from .live import run

            run(**options)
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(1, f"safe-choir: {exc}\n")
