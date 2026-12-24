#!/bin/zsh
set -eu
TASK_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$TASK_DIR"

PY_BIN="${EASTON_PYTHON_BIN:-.venv-qwen/bin/python}"
if [ ! -x "$PY_BIN" ]; then
    PY_BIN="python3"
fi

exec "$PY_BIN" - "${PORT:-8000}" <<'PY'
from pathlib import Path
import os
import signal
import socket
import subprocess
import sys
import time


def is_running(target_pid: int) -> bool:
    probe = subprocess.run(["ps", "-p", str(target_pid), "-o", "stat="], capture_output=True, text=True)
    return probe.returncode == 0 and not probe.stdout.strip().upper().startswith("Z")


port = int(sys.argv[1])
root = Path.cwd().resolve()
pid_file = root / "reports" / "qwen-server.pid"
if not pid_file.exists():
    print("No running Easton server PID was recorded.")
    raise SystemExit(0)

raw_pid = pid_file.read_text(encoding="utf-8").strip()
if not raw_pid.isdigit():
    pid_file.unlink(missing_ok=True)
    print("Removed stale Easton server PID file.")
    raise SystemExit(0)

pid = int(raw_pid)
result = subprocess.run(["ps", "-p", str(pid), "-o", "args="], capture_output=True, text=True)
if result.returncode != 0 or not is_running(pid):
    pid_file.unlink(missing_ok=True)
    print("The recorded Easton server is already stopped.")
    raise SystemExit(0)

proc_cwd = None
proc_link = Path(f"/proc/{pid}/cwd")
if proc_link.exists():
    try:
        proc_cwd = proc_link.resolve()
    except OSError:
        proc_cwd = None
if proc_cwd is None:
    cwd_out = subprocess.run(["lsof", "-a", "-p", str(pid), "-d", "cwd", "-Fn"], capture_output=True, text=True)
    for line in cwd_out.stdout.splitlines():
        if line.startswith("n"):
            proc_cwd = Path(line[1:]).resolve()
            break

if "-m uvicorn server:app" not in result.stdout or proc_cwd != root:
    raise SystemExit("The recorded PID belongs to a different process; nothing was stopped.")

os.kill(pid, signal.SIGTERM)
deadline = time.monotonic() + 10.0
while time.monotonic() < deadline:
    alive = is_running(pid)
    with socket.socket() as probe:
        port_open = probe.connect_ex(("127.0.0.1", port)) == 0
    if not alive and not port_open:
        break
    time.sleep(0.05)
else:
    if is_running(pid):
        raise SystemExit("Timed out waiting for the local Easton server to stop.")

pid_file.unlink(missing_ok=True)
print("Stopped the local Easton server and released its model memory.")
PY
