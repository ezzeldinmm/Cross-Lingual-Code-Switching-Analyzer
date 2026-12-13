"""Run one manually selected Option 1 experiment."""
from pathlib import Path
import subprocess
import sys
import os

root = Path(__file__).resolve().parent
environment = dict(os.environ)
environment["PYTHONPATH"] = str(root / "src") + os.pathsep + environment.get("PYTHONPATH", "")
arguments = sys.argv[1:]
if not any(arg == "--data" or arg.startswith("--data=") for arg in arguments):
    arguments += ["--data", str(root / "data/prepared_final_aug")]
subprocess.run([sys.executable, "-B", "-m", "codeswitch.train", *arguments],
               env=environment, check=True)
