"""Runner + watchdog for the s34 test runs, without hidden PowerShell (the antivirus flagged the .ps1 queues).

Runs `s34_test_backbones.py train` as a child process, logging to outputs/logs_test_backbones_v2.txt. On the 4 GB card
training sometimes spills into shared GPU memory and epochs get 5-30x slower; if the log is not written for STALE
seconds (a normal epoch is ~1.5 min), the child tree is killed and relaunched - every run resumes from last.pt.
After train finishes, `evaluate` runs once and the log ends with "TEST DONE".

  python s36_run_test_watchdog.py      (start via run_test_watchdog.bat, in a visible window)
"""
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOG = HERE / "outputs" / "logs_test_backbones_v2.txt"
STALE = 240
ENV = {**os.environ, "HF_HUB_OFFLINE": "1", "PYTHONUNBUFFERED": "1"}


def note(msg):
    line = f"=== {msg} {datetime.now():%Y-%m-%d %H:%M:%S}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def start(step):
    with open(LOG, "a", encoding="utf-8") as f:
        return subprocess.Popen([sys.executable, "s34_test_backbones.py", step], cwd=HERE, env=ENV,
                                stdout=f, stderr=subprocess.STDOUT)


def kill_tree(p):
    # the venv python.exe is a launcher with a child interpreter: kill both
    subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
    p.wait()


def train():
    while True:
        note("TRAIN")
        p = start("train")
        while p.poll() is None:
            time.sleep(30)
            if time.time() - LOG.stat().st_mtime > STALE:
                note(f"log idle > {STALE}s (GPU memory spill?) -> restart")
                kill_tree(p)
                time.sleep(10)
                break
        else:
            if p.returncode == 0:
                return
            note(f"train exited with code {p.returncode} -> stop")
            sys.exit(p.returncode)


if __name__ == "__main__":
    train()
    note("EVALUATE")
    rc = start("evaluate").wait()
    note("TEST DONE" if rc == 0 else f"evaluate failed with code {rc}")
