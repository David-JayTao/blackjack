"""Record provenance of regenerable training shards without publishing the arrays."""
import csv
import hashlib
from pathlib import Path

import numpy as np

root=Path(__file__).resolve().parent
with (root/"results/training_manifest.csv").open("w",newline="",encoding="utf-8") as f:
    w=csv.writer(f)
    w.writerow(("partition","seed_offset","first","prefixes","states","futures","dropped","sha256"))
    for part,base in (("retrain",1240000000),("validate",1250000000)):
        accumulated=set()
        paths=sorted((root/"data"/part).glob("*.bin"))
        assert paths,part
        for path in paths:
            raw=path.read_bytes()
            data=np.frombuffer(raw,dtype="<f4").reshape(-1,80)
            ids,count=np.unique(data[:,0],return_counts=True)
            assert np.all(count==7) and not accumulated.intersection(ids)
            accumulated.update(ids)
            discards=path.with_suffix(".drop").read_text().splitlines()
            expected=2000 if part=="retrain" else 1000
            first=int(path.stem)
            assert len(ids)+len(discards)==expected
            assert set(map(int,ids))|{int(d.split(",")[1])-base for d in discards}==set(range(first,first+expected))
            w.writerow((part,base,first,len(ids),len(data),3,len(discards),hashlib.sha256(raw).hexdigest()))
        print(part,len(accumulated),len(accumulated)*7)

