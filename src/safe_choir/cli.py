"""Command-line entry point."""

import argparse
from importlib.metadata import version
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
        help="events (typing, writing, impact, click) or a list from "
        + ", ".join(PROFILES),
    )
    parser.add_argument("--strength", type=float, default=0.6)
    parser.add_argument(
        "--auto",
        dest="automatic",
        action="store_true",
        help="experimental balanced gating, may expose events and their onset",
    )


def _window(text):
    values = text.split(":")
    if len(values) != 2 or not all(values):
        raise argparse.ArgumentTypeError("expected START:END in seconds, e.g. 2.5:4")
    return tuple(values)


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="safe-choir", description="Local microphone masking"
    )
    parser.add_argument(
        "--version", action="version", version="%(prog)s " + version("safe-choir")
    )
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser(
        "demo", help="create an offline listening demo with synthetic audio"
    )
    demo.add_argument(
        "output", nargs="?", default="safe-choir-demo.html", help="new HTML file"
    )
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
    protect.add_argument(
        "--strict-window",
        dest="strict_windows",
        type=_window,
        action="append",
        default=[],
        metavar="START:END",
        help="replace all sound during this interval in seconds. Repeat for more intervals. --mode applies elsewhere.",
    )
    generate = commands.add_parser("generate", help="synthesize a standalone noise WAV")
    generate.add_argument("output")
    generate.add_argument(
        "--profile",
        default="adaptive",
        help="a noise profile or events for all four event sounds",
    )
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
            if options.get("strict_windows"):
                print(
                    "Warning, audio outside Strict windows is unmasked.",
                    file=sys.stderr,
                )
            else:
                print("Warning, unmasked audio enabled.", file=sys.stderr)
        elif options["automatic"] and options["mode"] == "balanced":
            print(
                "Experimental gating may miss events and expose first sounds.",
                file=sys.stderr,
            )
    try:
        if command == "demo":
            from .demo import write_demo

            print(write_demo(options["output"]))
        elif command in ("protect", "generate"):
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
