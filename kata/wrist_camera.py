"""Publish one wrist on the local, serial-bound JPEG ring."""
import argparse
import json
from pathlib import Path
import signal
from threading import Event

from kaina_policy.integrations.wrist_cameras import frames


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("side", choices=("left", "right"))
    parser.add_argument("--profile", type=Path, default=Path("/kata/library/profiles/sadocupyakan-v2.json"))
    args = parser.parse_args()
    settings = json.loads(args.profile.read_text())["cameras"]["wrist"]
    stop = Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    for _ in frames(args.side, settings[args.side + "_serial"], stop, settings=settings):
        pass


if __name__ == "__main__":
    main()
