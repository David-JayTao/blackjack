"""用同一已验收打包器生成默认候选的个人包。"""
import argparse
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT=Path(__file__).resolve().parent
BASE=ROOT.parent/"round3"


def build(name, outdir, pinyin, student_name, student):
    with tempfile.TemporaryDirectory() as tmp:
        kit=Path(tmp)
        shutil.copy(BASE/"make_entry.py",kit)
        if name=="tree":
            source=ROOT/"agent"
            lock=ROOT/"tree.sha256"
        else:
            source=BASE/"agents"/name
            lock=BASE/(name+".sha256")
        dest=kit/"agents"/"flex"
        dest.mkdir(parents=True)
        shutil.copy(lock,kit/"flex.sha256")
        for filename in ("player.py","requirements.txt","rank.json"):
            shutil.copy(source/filename,dest)
        return subprocess.run([sys.executable,str(kit/"make_entry.py"),"--pinyin",pinyin,
            "--name",student_name,"--student",student,"--out",outdir], check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--variant",choices=("Flex","lite","tree"))
    parser.add_argument("--out",default=".")
    p=parser.parse_args()
    selected=p.variant or (ROOT/"selected.txt").read_text().strip()
    build("flex" if selected=="Flex" else selected,p.out,
          input("拼音姓名 > ").strip(),input("中文姓名 > ").strip(),input("学号 > ").strip())

