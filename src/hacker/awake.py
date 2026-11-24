"""Keep the machine awake while a long run is in progress.

Idle sleep stops a multi-hour eval halfway (and a laptop on battery sleeps sooner). This
blocks idle/system sleep for the lifetime of the current process and releases it when the
process exits. Closing the lid on macOS still sleeps the machine (only
`sudo pmset -a disablesleep 1` prevents that) — use `hacker eval --resume` to continue.
Disable with HACKER_NO_KEEP_AWAKE=1.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import threading
import time


def keep_awake() -> str:
    """Start the platform's sleep inhibitor tied to this process; returns what was used."""
    if os.environ.get("HACKER_NO_KEEP_AWAKE"):
        return "disabled"
    pid = str(os.getpid())
    quiet = {"stdout": subprocess.DEVNULL, "stderr": subprocess.DEVNULL}
    try:
        if sys.platform == "win32":
            import ctypes

            es_continuous, es_system_required = 0x80000000, 0x00000001

            def loop() -> None:
                while True:
                    ctypes.windll.kernel32.SetThreadExecutionState(
                        es_continuous | es_system_required
                    )
                    time.sleep(60)

            threading.Thread(target=loop, daemon=True).start()
            return "SetThreadExecutionState"
        if sys.platform == "darwin" and shutil.which("caffeinate"):
            # -i: no idle sleep, -s: no system sleep on AC power, -w: until this pid exits.
            subprocess.Popen(["caffeinate", "-i", "-s", "-w", pid], **quiet)
            return "caffeinate"
        if shutil.which("systemd-inhibit"):
            watcher = f"while kill -0 {pid} 2>/dev/null; do sleep 30; done"
            subprocess.Popen(
                ["systemd-inhibit", "--what=sleep:idle", "--why=hacker run", "sh", "-c", watcher],
                **quiet,
            )
            return "systemd-inhibit"
    except Exception:  # noqa: BLE001 — never fail a run because of the inhibitor
        return "unavailable"
    return "unavailable"
