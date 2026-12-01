"""Launch the scanner or regenerate its printable target."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "board":
        parser = argparse.ArgumentParser(prog="bibazu-part-scanner board")
        parser.add_argument("--output", type=Path, default=Path("assets"), help="Zielordner")
        options = parser.parse_args(args[1:])
        from .board import generate_board

        try:
            for path in generate_board(options.output):
                print(path)
        except ModuleNotFoundError as exc:
            if exc.name != "cairo":
                raise
            parser.exit(1, "Für die PDF-Erzeugung wird PyCairo (python3-cairo) benötigt.\n")
        return 0

    parser = argparse.ArgumentParser(description="BiBaZu Part Scanner")
    parser.add_argument("--replay", type=Path, help="Bildordner beim Start öffnen")
    parser.epilog = "Druckvorlage erzeugen mit bibazu-part-scanner board --help."
    options = parser.parse_args(args)
    from .gui import main as launch_gui

    return launch_gui(replay=options.replay)


if __name__ == "__main__":
    raise SystemExit(main())
