"""Preserve the first engineering shards and restart Swiss with the unique shoe map."""
from pathlib import Path
import os
import signal
import time

ROOT=Path(__file__).resolve().parent
pid=int((ROOT/"logs/league.pid").read_text())
cmd=Path(f"/proc/{pid}/cmdline").read_bytes()
assert b"round6/run_all.sh" in cmd and b"league" in cmd
def descend(p):
    try:
        kids=list(map(int,Path(f"/proc/{p}/task/{p}/children").read_text().split()))
    except FileNotFoundError:
        return []
    return [p]+[z for c in kids for z in descend(c)]
children=descend(pid)
for p in children:
    try:
        os.kill(p,signal.SIGTERM)
    except ProcessLookupError:
        pass
time.sleep(2)
archive=ROOT/"results/engineering_swiss_v1"
archive.mkdir(exist_ok=False)
for name in ("swiss_pair","swiss_pair.config.json"):
    p=ROOT/"results/shards"/name
    p.rename(archive/name)
for name in ("league.supervisor.log","swiss_pair.log","league.pid"):
    p=ROOT/"logs"/name
    if p.exists():
        p.rename(archive/name)
print("Preserved engineering artifacts and stopped only the old Swiss worker tree",children)

