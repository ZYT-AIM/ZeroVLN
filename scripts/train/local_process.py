"""Check process identity using the Linux process start time."""
from pathlib import Path


def process_identity(pid, *, proc_root=Path("/proc")):
    try:
        fields = (proc_root / str(pid) / "stat").read_text().rsplit(")", 1)[1].split()
        return {"pid": int(pid), "start_ticks": fields[19], "state": fields[0]}
    except FileNotFoundError:
        return None


def same_process_alive(expected, *, proc_root=Path("/proc")):
    actual = process_identity(expected["pid"], proc_root=proc_root)
    return bool(actual and actual["start_ticks"] == str(expected["start_ticks"])
                and actual["state"] not in ("Z", "X"))
