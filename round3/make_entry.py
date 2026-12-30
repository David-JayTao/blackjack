"""Build the student's archive locally. No network or persistent profile."""
from pathlib import Path
import argparse, re, hashlib, io, zipfile, json

ROOT = Path(__file__).resolve().parent
FILES = ('player.py','requirements.txt','rank.json')

def make(pinyin, name, student, out, variant="flex"):
    if not re.fullmatch(r'[A-Z][a-z]*[A-Z][a-z]*',pinyin):
        raise ValueError('拼音应连写，姓和名分别首字母大写，如 ZhangSan。')
    if not name or any(ch in name for ch in '\n\r\0') or not re.fullmatch('[A-Za-z0-9]+',student):
        raise ValueError('请提供单行中文姓名和有效学号，保留开头的零。')
    if variant not in ('lite','flex'):
        raise ValueError('无效版本')
    source = ROOT/'agents'/variant
    files = {p:(source/p).read_bytes() for p in FILES}
    for row in (ROOT/(variant+'.sha256')).read_text(encoding='utf8').splitlines():
        digest, fname = row.split()
        if hashlib.sha256(files[fname]).hexdigest()!=digest:
            raise ValueError(f'{fname} 与已验收版本不同，请重新解压原始工具包。')
    compile(files['player.py'], 'player.py','exec')
    model = json.loads(files['rank.json'])
    if len(model['opening'])!=159 or len(model['final'][1])!=90:
        raise ValueError('模型资源不完整。')
    files['info.txt'] = f'{name}\n{student}\n'.encode('utf8')
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as z:
        for n,data in files.items():
            z.writestr(pinyin+'/'+n,data)
    with zipfile.ZipFile(buf) as z:
        if z.testzip() is not None or sorted(z.namelist())!=sorted(pinyin+'/'+n for n in files):
            raise ValueError('压缩包校验失败。')
        for n,data in files.items():
            if z.read(pinyin+'/'+n)!=data:raise ValueError('文件校验失败。')
    out=Path(out).resolve()
    out.mkdir(exist_ok=True,parents=True)
    path=out/(pinyin+'.zip')
    with path.open('xb') as f:f.write(buf.getvalue())
    return path

if __name__=='__main__':
    p=argparse.ArgumentParser(description='生成符合课程指南 5.1 节的个人 ZIP，默认输出到当前目录。')
    p.add_argument('--pinyin')
    p.add_argument('--name')
    p.add_argument('--student')
    p.add_argument('--out',default='.')
    p.add_argument('--variant',choices=['flex','lite'],default='flex',help='默认 flex，可用 lite 对照。')
    args=p.parse_args()
    try:
        path=make((args.pinyin or input('拼音姓名（如 ZhangSan）> ')).strip(),
                  (args.name or input('中文姓名 > ')).strip(),
                  (args.student or input('学号 > ')).strip(), args.out, args.variant)
    except FileExistsError:
        p.error('同名文件已存在，没有覆盖。请核对原文件或通过 --out 指定其他输出目录。')
    except (ValueError,EOFError) as e:
        p.error(str(e))
    print('已生成并校验',args.variant,path)
    print('请核对包中的 info.txt，提交这个以拼音命名的 ZIP。程序没有联网或发送文件。')
