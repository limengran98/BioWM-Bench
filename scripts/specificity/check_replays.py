"""Verify every array reconstructed from the archived independent replay lane."""
from pathlib import Path
import hashlib
import argparse
import numpy as np
from .inputs import CACHE, OUT, rows, npz
from .score import write


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("replay",type=Path)
    other=parser.parse_args().replay
    assert CACHE.resolve()!=other.resolve()
    records=[]
    for i,f in rows():
        name=f"F{i}.{f}.npz"
        primary,secondary=npz(CACHE/name),npz(other/name)
        assert primary.keys()==secondary.keys()
        sha=hashlib.sha256()
        for key,v in sorted(primary.items()):
            np.testing.assert_array_equal(v,secondary[key])
            sha.update(key.encode())
            sha.update(str(v.shape).encode())
            sha.update(v.tobytes())
        records.append(dict(id=f"F{i}",fold=f,arrays=len(primary),predicted_values=sum(x.size for x in primary.values()),
                            identical=1,sha256=sha.hexdigest()))
    write("replay_check",records)
    print("Matching primary/replay arrays",len(records),sum(r["arrays"] for r in records))


if __name__=="__main__":
    main()
