"""CLI entrypoint for LIBERO Demo2Code (forwards to projects.d2c.demo2code)."""
from projects.d2c.demo2code.__main__ import main

if __name__ == "__main__":
    raise SystemExit(main())
