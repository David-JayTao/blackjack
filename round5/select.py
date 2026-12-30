"""Apply the frozen deployment criterion and create one standalone submission directory."""
import csv
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parent
CANDIDATES=("FlexMLP","Blend","Ensemble")


def locked_files():
    lock=ROOT/"results/final_lock.sha256"
    for row in lock.read_text(encoding="utf-8").splitlines():
        sha,name=row.split()
        path=ROOT.parent/name
        if hashlib.sha256(path.read_bytes()).hexdigest()!=sha:
            raise ValueError(f"冻结发布文件校验失败 {name}")


def select():
    locked_files()
    with (ROOT/"results/league_final.summary.csv").open() as f:
        rows={(r["scope"],r["metric"],r["arm"]):r for r in csv.DictReader(f)}
    decisions={}
    for a in CANDIDATES:
        rank=rows["macro","rank",a]
        win=rows["macro","champion",a]
        pressure={k:float(rows[k,"rank",a]["delta"]) for k in ("volatile","unseen","Flex-heavy","independent")}
        rank_clear=float(rank["hi95"])<0
        win_clear=float(rank["hi95"])<.015 and float(win["lo95"])>0
        decisions[a]=dict(rank=float(rank["mean"]),rank_delta=float(rank["delta"]),
              rank_ci=[float(rank["lo95"]),float(rank["hi95"])],
              win=float(win["mean"]),win_delta=float(win["delta"]),win_ci=[float(win["lo95"]),float(win["hi95"])],
              pressure=pressure,eligible=(rank_clear or win_clear) and max(pressure.values())<=.10)
    passing=[a for a in CANDIDATES if decisions[a]["eligible"]]
    chosen=min(passing,key=lambda a:decisions[a]["rank"]) if passing else "Flex"
    summary={"default":chosen,"reference":"Flex","candidates":decisions}
    (ROOT/"results/selection.json").write_text(json.dumps(summary,indent=2)+"\n",encoding="utf-8")
    return chosen


def export(chosen):
    """Called after parity and official tests. Preserve unrelated files."""
    base=ROOT.parent
    source=base/"round3/agents/flex" if chosen=="Flex" else ROOT/"agents"/chosen
    dest=base/"submission"
    dest.mkdir(exist_ok=True)
    resources=["player.py","rank.json","requirements.txt"]
    if (source/"model.pt").is_file():
        resources.append("model.pt")
    if (dest/"model.pt").exists() and "model.pt" not in resources:
        raise FileExistsError("旧版提交目录含网络权重，请另存目录后再导出。")
    for file in resources:
        data=(source/file).read_bytes()
        target=dest/file
        if target.exists() and target.read_bytes()!=data:
            raise FileExistsError(target)
        target.write_bytes(data)
    (dest/"info.txt.template").write_text("中文姓名\n学号\n",encoding="utf-8")
    (dest/"files.sha256").write_text("".join(
        f"{hashlib.sha256((dest / name).read_bytes()).hexdigest()}  {name}\n" for name in resources),
        encoding="utf-8",newline="\n")
    (dest/"selected.txt").write_text(chosen+"\n",encoding="utf-8")


if __name__=="__main__":
    choice=select()
    export(choice)
    print("当前默认参赛版本",choice)

