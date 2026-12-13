"""Rebuild the training data from this project's local sources and Excel."""
from pathlib import Path
import os
import subprocess
import sys

root = Path(__file__).resolve().parent
environment = dict(os.environ)
environment["PYTHONPATH"] = str(root / "src") + os.pathsep + environment.get("PYTHONPATH", "")
subprocess.run([sys.executable, "-B", str(root / "scripts/prepare_with_franco.py"), *sys.argv[1:]],
               env=environment, check=True)
