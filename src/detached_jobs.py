"""Run ``install_datasets.py`` steps in tmux so they outlive the notebook.

A step runs in a tmux session named after it and logs to
``$ZERORAG_SCRATCH_ROOT/logs/<step>.log``.  If VS Code disconnects or the
kernel dies, the step keeps running; calling ``run(step)`` again follows the
existing session instead of starting a second copy.  Only the pod stopping
kills it.
"""

from __future__ import annotations

import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path


SRC_DIR = Path(__file__).resolve().parent
# Variables the step needs that a fresh tmux session would not inherit
FORWARDED_ENVIRONMENT = ("ZERORAG_SCRATCH_ROOT", "HF_HOME", "PIP_CACHE_DIR")
EXIT_MARKER = "STEP_EXIT_CODE="


def log_path(step: str) -> Path:
    return Path(os.environ["ZERORAG_SCRATCH_ROOT"]) / "logs" / f"{step}.log"


def is_running(step: str) -> bool:
    return subprocess.run(
        ["tmux", "has-session", "-t", f"={step}"],
        capture_output=True,
        check=False,
    ).returncode == 0


def launch(step: str) -> None:
    """Start ``step`` in a detached tmux session, unless it is already running."""

    if is_running(step):
        print(f"{step} is already running; following it", flush=True)
        return
    log = log_path(step)
    log.parent.mkdir(parents=True, exist_ok=True)
    # A previous run's log would otherwise be followed until bash truncates it
    log.unlink(missing_ok=True)
    environment = " ".join(
        f"{name}={shlex.quote(os.environ[name])}"
        for name in FORWARDED_ENVIRONMENT
        if name in os.environ
    )
    script = (
        f"cd {shlex.quote(str(SRC_DIR))} && "
        f"env {environment} {shlex.quote(sys.executable)} -u install_datasets.py {shlex.quote(step)} "
        f"> {shlex.quote(str(log))} 2>&1; "
        f"echo {EXIT_MARKER}$? >> {shlex.quote(str(log))}"
    )
    subprocess.run(["tmux", "new-session", "-d", "-s", step, "bash", "-c", script], check=True)
    print(f"Started {step} in tmux session {step!r}, log: {log}", flush=True)


def exit_code(step: str) -> int | None:
    """Return the step's exit code, or ``None`` if it has not finished."""

    log = log_path(step)
    if not log.exists():
        return None
    match = re.search(rf"{EXIT_MARKER}(\d+)\s*$", log.read_text(encoding="utf-8", errors="replace"))
    return int(match.group(1)) if match else None


def follow(step: str, poll_seconds: float = 5.0) -> int:
    """Print the step's log as it grows and return its exit code."""

    log = log_path(step)
    offset = 0
    while True:
        if log.exists():
            with log.open("r", encoding="utf-8", errors="replace") as handle:
                handle.seek(offset)
                chunk = handle.read()
                offset = handle.tell()
            if chunk:
                print(chunk, end="", flush=True)
        if not is_running(step):
            code = exit_code(step)
            return 1 if code is None else code
        time.sleep(poll_seconds)


def run(step: str) -> None:
    """Launch ``step`` (or attach to it) and block until it finishes."""

    launch(step)
    code = follow(step)
    if code != 0:
        raise RuntimeError(f"{step} failed with exit code {code}; see {log_path(step)}")
    print(f"{step} finished", flush=True)


def status(step: str, lines: int = 3) -> None:
    """Print whether ``step`` is running and its last few log lines."""

    log = log_path(step)
    if is_running(step):
        state = "running"
    else:
        code = exit_code(step)
        state = "not started" if not log.exists() else f"finished (exit code {code})"
    print(f"{step}: {state}")
    if log.exists():
        # Progress bars redraw with carriage returns; keep only the latest frame
        text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
        for line in [line for line in text.splitlines() if line.strip()][-lines:]:
            print(f"    {line}")
