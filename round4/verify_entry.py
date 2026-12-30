"""Verify a personal archive in an isolated directory using the official engine."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
from zipfile import ZipFile

CODE = """
import importlib
import sys
import numpy as np
from blackjack import BlackJack, Player
from inspect import signature
Agent = importlib.import_module(f"{sys.argv[1]}.player").Agent
assert issubclass(Agent, Player)
assert list(signature(Agent.__init__).parameters) == ["self", "id"]
np.random.seed(430078)
players = [Agent(i) for i in range(6)]
game = BlackJack(players, 6, 60, 100, 1000)
positions = [set() for _ in players]
for _ in range(50):
    ranks = game.run()
    for p, rank, visited in zip(players, ranks, positions):
        assert 1 <= rank <= 6
        assert p.cash == game.position_chips[p.pos]
        visited.add(p.pos)
assert all(len(s) == 6 for s in positions)
print("50 official games passed. All six seats and balances verified.")
"""


def verify(archive, variant):
    base = Path(__file__).resolve().parent.parent
    source = base / "round3" / "agents" / variant
    name = archive.stem
    files = ("player.py", "rank.json", "requirements.txt", "info.txt")
    with TemporaryDirectory() as temp, ZipFile(archive) as z:
        assert sorted(z.namelist()) == sorted(f"{name}/{f}" for f in files)
        assert z.testzip() is None
        lines = z.read(f"{name}/info.txt").decode("utf-8").splitlines()
        assert len(lines) == 2 and all(lines)
        for f in files[:-1]:
            assert z.read(f"{name}/{f}") == (source / f).read_bytes()
        z.extractall(temp)
        shutil.copyfile(base / "blackjack.py", Path(temp) / "blackjack.py")
        subprocess.run([sys.executable, "-c", CODE, name], cwd=temp, check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--variant", choices=("flex", "lite"), default="flex")
    args = parser.parse_args()
    verify(args.archive, args.variant)

