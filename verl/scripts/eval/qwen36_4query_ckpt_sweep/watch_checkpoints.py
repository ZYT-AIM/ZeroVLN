"""Manage subprocess groups used by local collection and evaluation."""
import os
from pathlib import Path
import signal
import subprocess
import time


def process_group_members(pgid: int) -> list[tuple[int, str]]:
    """Return live (including zombie) processes in one process group."""
    result = subprocess.run(
        ["ps", "-eo", "pid=,pgid=,stat="], check=False,
        text=True, capture_output=True)
    members = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[1].isdigit() and int(fields[1]) == pgid:
            members.append((int(fields[0]), fields[2]))
    return members


def stop_vllm(pid_file: Path) -> None:
    if not pid_file.exists():
        return
    try:
        pid = int(pid_file.read_text().strip())
    except Exception:
        return
    # The PID is also the process-group ID because the launcher uses setsid.
    # Waiting only for the group leader is insufficient: vLLM workers can keep
    # CUDA contexts alive after the shell/API process exits.
    subprocess.run(["kill", "-TERM", "--", f"-{pid}"], check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(60):
        live = [(member, stat) for member, stat in process_group_members(pid)
                if not stat.startswith("Z")]
        if not live:
            break
        time.sleep(1)
    else:
        subprocess.run(["kill", "-KILL", "--", f"-{pid}"], check=False,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(30):
            live = [(member, stat) for member, stat in process_group_members(pid)
                    if not stat.startswith("Z")]
            if not live:
                break
            time.sleep(1)
        else:
            raise RuntimeError(f"vLLM process group {pid} survived SIGKILL: {live}")
    pid_file.unlink(missing_ok=True)


def stop_process_group(process: subprocess.Popen | None, timeout: float = 30.0) -> None:
    """Stop a child session and every descendant holding a CUDA context."""
    if process is None or process.poll() is not None:
        return
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait(timeout=10)
