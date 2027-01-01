"""Verify Round 6 delivery after the final frozen analysis."""
import csv
import hashlib
import json
from pathlib import Path

from .report import OUT,REPORT,TARGETS,passed


def verify():
    phases={}
    for phase,target in TARGETS.items():
        done,expected,valid=passed(phase)
        assert done==expected==target and valid>0,(phase,done,expected,valid)
        stats=OUT/f"{phase}_summary.csv"
        with stats.open(encoding="utf-8",newline="") as f:
            rank=next(r for r in csv.DictReader(f)
                      if (r["scope"],r["metric"],r["arm"])==("macro","rank","Flex"))
        assert int(rank["n"])==valid
        assert (OUT/f"{phase}_raw.csv.gz").stat().st_size>0
        assert len(json.loads((OUT/f"{phase}_failures.json").read_text()))==target-valid
        phases[phase]=dict(seeds=target,valid=valid,sha256=hashlib.sha256(stats.read_bytes()).hexdigest())
    files=["executive_summary.md","final_report.md","final_report.pdf","architecture_comparison.md",
           "ablation_report.md","complexity_report.md","case_studies.md"]
    file_hashes={}
    for name in files:
        data=(REPORT/name).read_bytes()
        assert len(data)>1024,name
        if name.endswith(".pdf"):
            assert data.startswith(b"%PDF-") and b"%%EOF" in data[-1024:]
        file_hashes[name]=hashlib.sha256(data).hexdigest()
    figure=REPORT.parent/"figures"
    for k in range(1,21):
        paths={ext:list(figure.glob(f"{k:02d}_*.{ext}")) for ext in ("png","pdf")}
        assert all(len(p)==1 and p[0].stat().st_size>1024 for p in paths.values()),k
        assert paths["png"][0].stem==paths["pdf"][0].stem
        for files in paths.values():
            f=files[0]
            file_hashes["figures/"+f.name]=hashlib.sha256(f.read_bytes()).hexdigest()
    return dict(phases=phases,deliverables=file_hashes)


if __name__=="__main__":
    path=OUT/"delivery_validation.json"
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(verify(),indent=2),encoding="utf-8")
    temp.replace(path)
    print("Verified complete phases, reports, 20 PNG and 20 vector PDF figures.")
