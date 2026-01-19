from __future__ import annotations

import sys

from drone_path.cli import main as cli_main
from drone_path.config import Settings
from drone_path.runner import run


def main() -> int:
    if len(sys.argv) > 1:
        return cli_main(sys.argv[1:])
    return run(Settings())


if __name__ == "__main__":
    raise SystemExit(main())
