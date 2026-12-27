"""Kill phase43 run_eval jobs that hang (T105, 2026-12-26: under GPU memory pressure a job's EGL / MuJoCo context
creation can spin forever before the first episode; run_jobs has no timeout, so the slot would stay blocked).

Every 60 s: for each run_eval.py process of this user whose --out lies under phase43_paper, if <out>/run.log has not
changed for --stale minutes (an episode prints every ≤ 2 min, model load ≤ 3 min), counted from the later of its last
write and the process start, SIGKILL it (fixed 2026-12-27: a refilled job appends to its old run.log, which the first
version read as idle and killed at once). The runner then
records the job as FAIL (rc -9) and moves on; finished episodes stay (run_eval resumes per episode), so a later
libero-run / vis-run fills the job. Every kill is logged.

  python watchdog.py [--stale 15]
"""

from __future__ import annotations

import argparse
import os
import signal
import time
from pathlib import Path

OUT = "/outputs/VLA-MI/circuit_tracing/phase43_paper"


def proc_start(d: Path) -> float:
    """Start time (epoch s) of the process /proc/<pid>."""
    ticks = int((d / "stat").read_text().rsplit(")", 1)[1].split()[19])  # field 22 starttime
    btime = next(int(x.split()[1]) for x in Path("/proc/stat").read_text().splitlines() if x.startswith("btime"))
    return btime + ticks / os.sysconf("SC_CLK_TCK")


def scan(stale: float, log: Path) -> None:
    me = os.getuid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            if d.stat().st_uid != me:
                continue
            argv = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        args = [x.decode(errors="replace") for x in argv if x]
        if not any(a.endswith("scripts/shortcut/run_eval.py") for a in args) or "--out" not in args:
            continue
        out = args[args.index("--out") + 1]
        if not out.startswith(OUT):
            continue
        rl = Path(out) / "run.log"
        try:  # idle since the later of the log's last write and the process start (a refill appends to an old log)
            age = (time.time() - max(rl.stat().st_mtime, proc_start(d))) / 60
        except (OSError, ValueError, IndexError, StopIteration):
            continue
        if age > stale:
            try:
                os.kill(int(d.name), signal.SIGKILL)
            except OSError as e:
                msg = f"kill failed {e}"
            else:
                msg = "killed"
            with log.open("a") as f:
                f.write(f"{time.strftime('%m-%d %H:%M:%S')} {msg} pid {d.name} {out} (run.log idle {age:.0f} min)\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stale", type=float, default=15)
    a = ap.parse_args()
    log = Path(OUT) / "logs" / "watchdog.log"
    with log.open("a") as f:
        f.write(f"{time.strftime('%m-%d %H:%M:%S')} start pid {os.getpid()} stale {a.stale} min\n")
    while True:
        scan(a.stale, log)
        time.sleep(60)


if __name__ == "__main__":
    main()
