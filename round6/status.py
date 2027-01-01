"""Report process state and progress without reading current scores."""
import json
from pathlib import Path
import os
import time

ROOT=Path(__file__).resolve().parent
directory=ROOT/"results/shards"
for file in sorted(directory.glob("*.config.json")):
    c=json.loads(file.read_text())
    phase=c["phase"]
    expected=c["n"]*len(c["families"])
    parts=list((directory/phase).glob("*.done"))
    records=[json.loads(p.read_text()) for p in parts]
    done=sum(r["end"]-r["start"] for r in records)
    valid=sum(r["valid"] for r in records)
    oldest=min((p.stat().st_mtime for p in parts),default=time.time())
    elapsed=time.time()-oldest
    speed=done/elapsed if len(parts)>1 and elapsed>0 else None
    eta=(expected-done)/speed/60 if speed and done<expected else 0.
    print(f"{phase:14s} {done:>7,d}/{expected:<7,d} valid={valid:>7,d}",
          f"rate≈{speed:.2f} clusters/s ETA≈{eta:.0f} min" if speed and done<expected else "",
          flush=True)
for p in sorted((ROOT/"logs").glob("*.pid")):
    try:
        pid=int(p.read_text())
        os.kill(pid,0)
        status=Path(f"/proc/{pid}/stat").read_text().split()[2]
        print(f"{p.stem}: PID {pid}, {'ended' if status=='Z' else 'running'}")
    except (ProcessLookupError,FileNotFoundError):
        print(f"{p.stem}: no running supervisor")

