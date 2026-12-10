"""
Make Windows collect news every 30 minutes while the laptop is on.

Usage:
    python -m news_model.schedule install
    python -m news_model.schedule remove
    python -m news_model.schedule status
"""

import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from xml.sax.saxutils import escape

from market_model.config import ROOT

NAME = "NIFTY50 news collector"
PYTHON = ROOT / ".venv" / "Scripts" / "pythonw.exe"      # pythonw: no black window every half hour
TASK = """<?xml version="1.0" encoding="UTF-16"?>
<Task version="1.2" xmlns="http://schemas.microsoft.com/windows/2004/02/mit/task">
  <RegistrationInfo><Description>Collects NIFTY 50 headlines for the AI_stocks project.</Description></RegistrationInfo>
  <Triggers><TimeTrigger>
    <Repetition><Interval>PT30M</Interval></Repetition>
    <StartBoundary>{start}</StartBoundary>
  </TimeTrigger></Triggers>
  <Settings>
    <MultipleInstancesPolicy>IgnoreNew</MultipleInstancesPolicy>
    <DisallowStartIfOnBatteries>false</DisallowStartIfOnBatteries>
    <StopIfGoingOnBatteries>false</StopIfGoingOnBatteries>
    <StartWhenAvailable>true</StartWhenAvailable>
    <RunOnlyIfNetworkAvailable>true</RunOnlyIfNetworkAvailable>
    <ExecutionTimeLimit>PT10M</ExecutionTimeLimit>
    <Priority>7</Priority>
  </Settings>
  <Actions><Exec>
    <Command>{python}</Command>
    <Arguments>-X utf8 -m news_model.live_news</Arguments>
    <WorkingDirectory>{root}</WorkingDirectory>
  </Exec></Actions>
</Task>
"""


def main():
    command = sys.argv[1] if len(sys.argv) == 2 else ""
    if command == "install":
        if not PYTHON.exists():
            sys.exit("The .venv folder is missing; see news_model/requirements.txt")
        xml = TASK.format(start=datetime.now().strftime("%Y-%m-%dT%H:%M:00"), python=escape(str(PYTHON)), root=escape(str(ROOT)))
        with tempfile.TemporaryDirectory() as folder:
            file = Path(folder) / "task.xml"
            file.write_text(xml, encoding="utf-16")
            done = subprocess.run(["schtasks", "/Create", "/TN", NAME, "/XML", str(file), "/F"])
    elif command == "remove":
        done = subprocess.run(["schtasks", "/Delete", "/TN", NAME, "/F"])
    elif command == "status":
        done = subprocess.run(["schtasks", "/Query", "/TN", NAME, "/V", "/FO", "LIST"])
    else:
        sys.exit(__doc__)
    sys.exit(done.returncode)


if __name__ == "__main__":
    main()
