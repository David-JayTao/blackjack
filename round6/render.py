"""Render the current Chinese report and vector figures with XeLaTeX."""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess

from .adapters import ROOT

REPORT=ROOT/"round6/reports"
FIG=ROOT/"round6/figures"

def text(s):
    s=re.sub(r"\[([^\]]+)\]\([^)]*\)",r"\1",s)
    s=s.replace("**","").replace("`","")
    mapping={"\\":r"\textbackslash{}","{":r"\{","}":r"\}","#":r"\#","$":r"\$","%":r"\%",
             "&":r"\&","_":r"\_\allowbreak{}","^":r"\textasciicircum{}","~":r"\textasciitilde{}","±":r"\ensuremath{\pm}","−":r"\ensuremath{-}",
             "μ":r"\ensuremath{\mu}","×":r"\ensuremath{\times}"}
    return "".join(mapping.get(c,c) for c in s)

def convert(lines):
    i=0
    dst=[]
    while i<len(lines):
        row=lines[i]
        if row.startswith("|"):
            table=[]
            while i<len(lines) and lines[i].startswith("|"):
                table.append([text(y.strip()) for y in lines[i].strip("|").split("|")])
                i+=1
            header=table[0];body=table[2:]
            # Fixed full-width cells wrap CJK and keep every column visible.
            ratios=[1/len(header)]*len(header)
            if header[0]=="指标" and len(header) in (4,6):
                ratios=[.28,.11,.12,.15,.21,.13] if len(header)==6 else [.46,.18,.18,.18]
            columns="".join(r">{\raggedright\arraybackslash}p{\dimexpr"
                            +rf"{r:.6f}\linewidth"+r"-2\tabcolsep\relax}" for r in ratios)
            dst.extend([r"\begingroup"+(r"\footnotesize" if len(header)>7 else r"\small"),
                        r"\begin{longtable}{"+columns+"}",r"\toprule",
                        " & ".join(header)+r" \\",r"\midrule",r"\endhead"])
            dst.extend(" & ".join(z)+r" \\" for z in body)
            dst.extend([r"\bottomrule",r"\end{longtable}",r"\endgroup"])
            continue
        if row.startswith("# "):
            dst.append(r"\section{"+text(row[2:])+"}")
        elif row.startswith("## "):
            dst.append(r"\subsection{"+text(row[3:])+"}")
        elif row.startswith("- "):
            dst.append(r"\noindent\textbullet\ "+text(row[2:])+r"\par")
        elif row.startswith("```"):
            i+=1
            while i<len(lines) and not lines[i].startswith("```"):
                i+=1
        else:
            dst.append(text(row))
        i+=1
    return "\n".join(dst)

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--tex",default=os.environ.get("BJ6_XELATEX"))
    p.add_argument("--draft",action="store_true")
    a=p.parse_args()
    exe=a.tex or shutil.which("xelatex") or "/mnt/c/texlive/2026/bin/windows/xelatex.exe"
    report=REPORT/"final_report.md"
    extra=[REPORT/n for n in ("architecture_comparison.md","complexity_report.md",
                              "ablation_report.md","case_studies.md")]
    body=convert(report.read_text(encoding="utf-8").splitlines()[1:])
    for q in extra:
        if q.exists():
            body+="\n\\clearpage\n"+convert(q.read_text(encoding="utf-8").splitlines())
    contents=[p for p in sorted(FIG.glob("*.pdf")) if p.is_file()]
    if contents:
        body+="\n\\clearpage\\section{实验图表}\n"
        small=0
        for pdf in contents:
            tall=pdf.name[:2] in {"04","05","16"}
            if small==2 or tall and small:
                body+="\n\\clearpage"
                small=0
            height=".76" if tall else ".39"
            body += (r"\begin{center}\includegraphics[width=.97\linewidth,height="+height+r"\textheight,keepaspectratio]"
                     +"{"+"../figures/"+pdf.name+"}"+r"\end{center}")
            small=2 if tall else small+1
    pre=r"""\documentclass[UTF8,fontset=fandol,a4paper,11pt]{ctexart}
\usepackage[margin=2.1cm]{geometry}
\usepackage{graphicx,array,longtable,booktabs,xcolor}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\setlength{\LTpre}{6pt}
\setlength{\LTpost}{6pt}
\setcounter{secnumdepth}{-1}
\begin{document}
\begin{center}
{\LARGE BlackJack Round 6}\par
\vspace{.25em}
{\large 独立配对、瑞士轮与复杂度分析}
\end{center}
"""
    path=REPORT/("progress_report.tex" if a.draft else "final_report.tex")
    if a.draft:
        pre+=r"\begin{center}\textbf{进度版，正式大样本仍在运行}\end{center}"
    path.write_text(pre+body+r"\end{document}",encoding="utf-8")
    with (ROOT/"round6/logs/latex.log").open("wb") as f:
        for _ in range(2):
            subprocess.run([exe,"-interaction=nonstopmode","-halt-on-error",path.name],
                           cwd=REPORT,stdout=f,stderr=subprocess.STDOUT,check=True)
    print(path.with_suffix(".pdf"))


if __name__=="__main__":
    main()

