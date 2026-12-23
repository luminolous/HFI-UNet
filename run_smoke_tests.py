"""Run the full smoke test suite and report execution time."""

import subprocess
import sys
import time


def main() -> int:
    """Run pytest on the tests/ directory and print total time.

    Returns:
        Exit code from pytest (0 = all passed, non-zero = failures).
    """
    start = time.time()
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "tests/", "--tb=short", "-v"],
        check=False,
    )
    elapsed = time.time() - start
    print(f"\nTotal smoke test runtime: {elapsed:.1f}s")
    return result.returncode


if __name__ == "__main__":
    sys.exit(main())
