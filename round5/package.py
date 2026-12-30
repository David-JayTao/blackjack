"""Create a course ZIP with the locked competition version."""
from argparse import ArgumentParser
import hashlib
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

ROOT=Path(__file__).resolve().parent
FILES=("player.py","rank.json","requirements.txt")


def build(pinyin,name,student,out,variant):
    if not re.fullmatch(r"[A-Z][a-z]*[A-Z][a-z]*",pinyin):
        raise ValueError("拼音需连写，姓与名首字母大写。")
    if not name.strip() or any(c in name for c in "\r\n\0") or not re.fullmatch(r"[A-Za-z0-9]+",student):
        raise ValueError("请填写完整姓名和学号。")
    if variant=="champion":
        folder=ROOT.parent/"submission"
        hashfile=folder/"files.sha256"
    elif variant=="Flex":
        folder=ROOT.parent/"round3/agents/flex"
        hashfile=ROOT.parent/"round3/flex.sha256"
    else:
        folder=ROOT/"agents"/variant
        hashfile=folder/"files.sha256"
    files=FILES + (("model.pt",) if (folder/"model.pt").is_file() else ())
    payload={f:(folder/f).read_bytes() for f in files}
    verified=set()
    for line in hashfile.read_text(encoding="utf-8").splitlines():
        digest,f=line.split()
        if f not in payload or hashlib.sha256(payload[f]).hexdigest()!=digest:
            raise ValueError(f"提交资源校验失败 {f}")
        verified.add(f)
    if verified!=set(payload):
        raise ValueError("提交资源校验不全。")
    compile(payload["player.py"],"player.py","exec")
    payload["info.txt"]=f"{name}\n{student}\n".encode("utf-8")
    out.mkdir(parents=True,exist_ok=True)
    archive=out/(pinyin+".zip")
    with archive.open("xb") as blob,ZipFile(blob,"w",ZIP_DEFLATED) as z:
        for f,content in payload.items():
            z.writestr(pinyin+"/"+f,content)
    with ZipFile(archive) as z:
        assert z.testzip() is None and all(z.read(pinyin+"/"+f)==b for f,b in payload.items())
    return archive


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument("--variant",choices=("champion","Flex","FlexMLP","Agree","Weighted","Iter","Blend"),default="champion")
    p.add_argument("--out",type=Path,default=Path("local_submission"))
    p.add_argument("--from-zip",type=Path,help="从已有的本地个人 ZIP 读取本人资料")
    a=p.parse_args()
    if a.from_zip:
        pinyin=a.from_zip.stem
        with ZipFile(a.from_zip) as z:
            name,student=z.read(pinyin+"/info.txt").decode("utf-8").splitlines()
    else:
        pinyin=input("拼音姓名 > ").strip()
        name=input("中文姓名 > ").strip()
        student=input("学号 > ").strip()
    print("已生成",build(pinyin,name,student,a.out,a.variant))


if __name__=="__main__":
    main()

