"""Read *one* native float output row; independent stdlib logsumexp on all 50,257 tokens."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import struct


def verify(raw, dtype, target_id, expected):
    fmt={"float32":"<f","float16":"<e","float64":"<d"}[dtype]
    if len(raw)!=50257*struct.calcsize(fmt) or type(target_id) is not int or not 0<=target_id<50257:
        raise ValueError("Wrong raw output row size or target ID")
    xs=[p[0] for p in struct.iter_unpack(fmt,raw)]
    if not all(map(math.isfinite,xs)):
        raise ValueError("Nonfinite native logits")
    m=max(xs)
    log_z=m+math.log(math.fsum(math.exp(x-m) for x in xs))
    true=xs[target_id];nll=log_z-true;sha=sha256(raw).hexdigest()
    if expected["byte_sha256"]!=sha or expected["target_logit"]!=true:
        raise ValueError("Mismatched native bytes or gathered target logit")
    if not all(math.isfinite(expected[k]) for k in ("log_z","nll")):
        raise ValueError("Nonfinite claimed witness")
    dz=abs(log_z-expected["log_z"]);dn=abs(nll-expected["nll"])
    if max(dz,dn)>1e-10:
        raise ValueError("Full-vocabulary cross entropy disagrees")
    return {"dtype":dtype,"length":len(xs),"raw_bytes":len(raw),"byte_sha256":sha,"target_id":target_id,
            "target_logit":true,"log_z":log_z,"nll":nll,"log_z_abs_error":dz,"nll_abs_error":dn}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw_little_endian",type=Path);p.add_argument("metadata",type=Path);p.add_argument("--output",type=Path)
    a=p.parse_args();s=json.loads(a.metadata.read_bytes())
    r=verify(a.raw_little_endian.read_bytes(),s["dtype"],s["target_id"],s)
    if a.output:
        with a.output.open("xb") as f:f.write((json.dumps(r,indent=2)+"\n").encode())
    print(json.dumps(r))
