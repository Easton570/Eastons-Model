#!/bin/zsh
set -e
TASK_DIR="${0:A:h}"
cd "$TASK_DIR"
exec .venv-qwen/bin/python - <<'PY'
from pathlib import Path
import os
import signal
import subprocess

root = Path.cwd()
pid_file = root / "reports" / "qwen-server.pid"
if not pid_file.exists():
    raise SystemExit("No Easton server PID was recorded.")
pid = int(pid_file.read_text())
result = subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True)
if result.returncode != 0:
    raise SystemExit("The recorded Easton server is already stopped.")
cwd = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], capture_output=True, text=True)
if "-m uvicorn server:app" not in result.stdout or f"n{root}" not in cwd.stdout.splitlines():
    raise SystemExit("The recorded PID belongs to a different process; nothing was stopped.")
os.kill(pid, signal.SIGTERM)
print("Stopping the local Easton server and releasing its model memory.")
PY
