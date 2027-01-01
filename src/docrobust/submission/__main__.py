"""`python -m docrobust.submission` is the same as `degradis`."""
import sys

from docrobust.submission.cli import main

if __name__ == "__main__":
    sys.exit(main())
