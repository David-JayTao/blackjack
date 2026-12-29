"""缺省只做隔离测试。提供本人资料时生成正式目录结构，资料不进入 Git。"""

import argparse, tempfile, zipfile, subprocess, sys, shutil, re
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("--pinyin")
parser.add_argument("--name")
parser.add_argument("--student")
parser.add_argument("--fallback", action="store_true")
args = parser.parse_args()
formal = any((args.pinyin, args.name, args.student))
if formal and not (
    args.name
    and args.student
    and args.pinyin
    and re.fullmatch("[A-Z][a-z]+[A-Z][a-z]+", args.pinyin)
):
    parser.error("请同时提供 --pinyin 拼音姓名 --name 中文姓名 --student 学号")
folder = args.pinyin or "DryRun"
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp)
    src = root / "src" / folder
    src.mkdir(parents=True)
    shutil.copy("pilot/player.py" if args.fallback else "candidate/player.py", src)
    shutil.copy("candidate/requirements.txt", src)
    info = (
        f"{args.name}\n{args.student}\n"
        if formal
        else Path("candidate/info.txt.template").read_text(encoding="utf8")
    )
    (src / "info.txt").write_text(info, encoding="utf8")
    archive = root / (folder + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as z:
        for file in src.iterdir():
            z.write(file, folder + "/" + file.name)
    clean = root / "clean"
    with zipfile.ZipFile(archive) as z:
        z.extractall(clean)
    shutil.copy("blackjack.py", clean)
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            f"""
import sys
sys.path.insert(0,'.')
from {folder}.player import Agent
from blackjack import BlackJack
import numpy as np
np.random.seed(9201)
players=[Agent(i) for i in range(6)]
g=BlackJack(players,6,60,100,1000)
for j in range(50):
    r=g.run()
    assert all(1<=x<=6 for x in r)
    assert all(h.cash==g.position_chips[h.pos] for h in players)
print('clean archive passed',len(players),50)
""",
        ],
        cwd=clean,
        check=True,
    )
    if formal:
        with open(archive.name, "xb") as out:
            out.write(archive.read_bytes())
