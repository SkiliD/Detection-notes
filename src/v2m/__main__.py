"""`python -m v2m` is the console entry point: same CLI, same exit code."""

from .cli import main

raise SystemExit(main())
