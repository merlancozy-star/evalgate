"""Allow running EvalGate via `python -m evalgate`."""

import sys
from evalgate.cli import main

if __name__ == "__main__":
    sys.exit(main())
