"""
Start everything with one command:  python run.py

Runs the prediction API and the website, then opens http://localhost:3000.
Press Ctrl+C to stop. Simulator accounts are saved, and catch up next time.
"""

import shutil
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
WEBSITE = ROOT / "website"


def main():
    npm = shutil.which("npm")
    if npm is None:
        sys.exit("Node.js is needed for the website. Install it from https://nodejs.org")
    if not (WEBSITE / "node_modules").exists():
        subprocess.run([npm, "install"], cwd=WEBSITE, check=True)
    subprocess.run([npm, "run", "build"], cwd=WEBSITE, check=True)

    programs = [
        subprocess.Popen([sys.executable, "-m", "uvicorn", "backend.main:app", "--port", "8000"], cwd=ROOT),
        subprocess.Popen([npm, "run", "start"], cwd=WEBSITE),
    ]
    try:
        time.sleep(5)
        webbrowser.open("http://localhost:3000")
        while all(p.poll() is None for p in programs):
            time.sleep(1)
        print("One of the programs stopped; see the messages above.")
    except KeyboardInterrupt:
        pass
    finally:
        for p in programs:
            if p.poll() is None:
                if sys.platform == "win32":      # npm starts Node as a child; stop both
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(p.pid)], capture_output=True)
                else:
                    p.terminate()


if __name__ == "__main__":
    main()
