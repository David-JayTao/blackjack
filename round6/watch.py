"""Complete-phase postprocessing and durable reporting. Never stops an experiment."""
import argparse
import json
from pathlib import Path
import os
import shutil
import subprocess
import sys
import time

from .adapters import ROOT
from .report import passed,OUT,REPORT,TARGETS

PHASES=tuple(TARGETS)
CASES=("cases/confirmed.csv","cases/extended.csv","cases/leaders_confirmed.csv","cases/audit.json",
       "module_cases/summary.csv","module_cases/extended.csv","module_branch_audit.csv")
LOG=ROOT/"round6/logs"
RECOVER={
    "primary":(("e3","e2","e1","native"),["bash","round6/run_all.sh","primary"]),
    "league":(("swiss_pair","swiss_joint","swiss_sens"),["bash","round6/run_all.sh","league"]),
    "extensions":(("abl","abl_holdout","ood"),["bash","round6/run_all.sh","extensions"]),
    "supplements":(("abl_combo","generalize"),["bash","round6/run_all.sh","supplements"]),
    "case_followup":((),["bash","round6/case_followup.sh"]),
}


def case_audited():
    path=OUT/"cases/audit.json"
    return path.is_file() and json.loads(path.read_text()).get("leader_candidates",0)==12


def invoke(module,*args):
    subprocess.run([sys.executable,"-m",module,*args],cwd=ROOT,check=True)


def poll_group(name,pid_path,restarts):
    pid=int(pid_path.read_text())
    try:
        proc=Path(f"/proc/{pid}")
        live=proc.joinpath("stat").read_text().split()[2]!="Z"
        belongs=b"round6/" in proc.joinpath("cmdline").read_bytes()
    except FileNotFoundError:
        live=belongs=False
    if live and belongs:
        return False
    if restarts.get(name,0)>=2:
        return False
    _,command=RECOVER[name]
    with (LOG/f"{name}.recovery.log").open("ab") as log:
        print("restarting incomplete supervisor",name,flush=True)
        env={**os.environ,"BJ6_PYTHON":sys.executable}
        env.setdefault("BJ6_EXT_JOBS","3")
        child=subprocess.Popen(command,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,
                               cwd=ROOT,start_new_session=True,env=env)
    pid_path.write_text(str(child.pid)+"\n")
    restarts[name]=restarts.get(name,0)+1
    return True


def loop(once=False,recover=False):
    cache=OUT/"report_state.json"
    state=json.loads(cache.read_text()) if cache.exists() else {"complete":[],"cases":False,"done":False}
    def checkpoint():
        draft=cache.with_suffix(".tmp")
        draft.write_text(json.dumps(state,indent=2),encoding="utf-8")
        draft.replace(cache)
    first=True
    while True:
        new=first
        first=False
        progress={}
        for phase in PHASES:
            done,target,valid=passed(phase)
            progress[phase]=[done,target,valid]
            if target and done==target and phase not in state["complete"]:
                invoke("round6.analyze",phase)
                invoke("round6.rollups",phase)
                if phase=="e3":
                    invoke("round6.stage_report")
                state["complete"].append(phase)
                checkpoint()
                new=True
        case=all((OUT/name).exists() for name in CASES) and case_audited()
        if recover and not (LOG/"stop_auto_resume").exists():
            restarts=state.setdefault("restarts",{})
            for name,(subphases,_) in RECOVER.items():
                pid_path=LOG/f"{name}.pid"
                needed=(not (OUT/"cases/leaders_confirmed.csv").exists() or not case_audited()) if name=="case_followup" else any(
                    progress[p][0]<progress[p][1] for p in subphases)
                if needed and pid_path.exists() and poll_group(name,pid_path,restarts):
                    checkpoint()
        if case and not state["cases"]:
            state["cases"]=True
            new=True
        complete=len(state["complete"])==len(PHASES) and case
        if once or new or complete or not (REPORT/"progress_report.pdf").exists():
            invoke("round6.report")
            invoke("round6.figures")
            invoke("round6.render",*([] if complete else ["--draft"]))
            if complete:
                invoke("round6.verify")
            state["done"]=complete
            checkpoint()
            print("report refreshed at",time.strftime("%F %T"),"complete",state["complete"],"final",complete,flush=True)
        if not once:
            stamp=dict(at=time.strftime("%F %T %z"),phase=progress,
                       load=os.getloadavg(),free_GiB=round(shutil.disk_usage(OUT).free/2**30,1))
            mem=next((line for line in Path("/proc/meminfo").read_text().splitlines()
                      if line.startswith("MemAvailable:")),None)
            if mem:
                stamp["available_RAM_GiB"]=round(int(mem.split()[1])/1024**2,2)
            print(json.dumps(stamp),flush=True)
        if once or complete:
            return
        time.sleep(90)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--once",action="store_true")
    p.add_argument("--recover",action="store_true")
    a=p.parse_args()
    loop(a.once,a.recover)

