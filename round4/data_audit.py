from pathlib import Path
import csv
import numpy as np

data=Path("round4/data")
out=Path("round4/results")
with (out/"collection.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(("shard","prefixes","rows","discards","sha256"))
    from hashlib import sha256
    for path in sorted(data.glob("*_*_*.bin")):
        r=np.fromfile(path,np.float32).reshape(-1,89)
        log=path.with_suffix(".log").read_text()
        assert np.isfinite(r).all()
        assert np.array_equal(np.unique(r[:,0],return_counts=True)[1], np.full(len(r)//7,7))
        assert (r[:,71]==0).all()
        w.writerow((path.stem,len(r)//7,len(r),log.count("shoe_empty"),sha256(path.read_bytes()).hexdigest()))
with (out/"continuations.csv").open("w",newline="") as f:
    w=csv.writer(f)
    w.writerow(("shard","common_prefixes","different_advantage_cells","total_advantage_cells","mean_abs_advantage_delta"))
    for flex in sorted(data.glob("900000000_*_1.bin")):
        old=data/(flex.stem[:-1]+"0.bin")
        a=np.fromfile(flex,np.float32).reshape(-1,7,89)
        b=np.fromfile(old,np.float32).reshape(-1,7,89)
        _,i,j=np.intersect1d(a[:,0,0],b[:,0,0],return_indices=True)
        assert np.array_equal(a[i,:,:71],b[j,:,:71])
        dif=np.abs(a[i,:,71:80]-b[j,:,71:80])
        w.writerow((flex.stem,len(i),np.count_nonzero(dif),dif.size,dif.mean()))

