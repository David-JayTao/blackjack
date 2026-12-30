"""用正式打包入口在临时目录生成、解压、导入并回归。"""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

from .pack import build

root = Path(__file__).resolve().parent
code = """
import numpy as np
from entry.YanZheng.player import Agent
from blackjack import BlackJack
np.random.seed(430078)
players = [Agent(i) for i in range(6)]
g = BlackJack(players, 6, 60, 100, 1000)
seats = [set() for _ in players]
for _ in range(50):
    ranks = g.run()
    for s, p, r in zip(seats, players, ranks):
        assert 1 <= r <= 6 and p.cash == g.position_chips[p.pos]
        s.add(p.pos)
assert all(len(s) == 6 for s in seats)
print("PASS 50 games, six reused agents, all positions, no ledger drift")
"""

for variant in sys.argv[1:] or ["flex", "lite", "tree"]:
    with tempfile.TemporaryDirectory() as tmp:
        p = Path(tmp)
        print(variant, flush=True)
        build(variant, tmp, "YanZheng", "验证", "000123")
        with zipfile.ZipFile(p/"YanZheng.zip") as z:
            assert z.testzip() is None
            assert z.read("YanZheng/info.txt").decode() == "验证\n000123\n"
            assert set(z.namelist()) == {"YanZheng/"+f for f in
                ["requirements.txt", "player.py", "info.txt", "rank.json"]}
            z.extractall(p/"entry")
        shutil.copyfile(root.parent/"blackjack.py", p/"blackjack.py")
        subprocess.run([sys.executable, "-c", code], cwd=p, check=True)

