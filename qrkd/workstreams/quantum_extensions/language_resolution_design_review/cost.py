"""Read only clocks and fit counters from existing RTX receipts. Project per-pair times, without training."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile
import json
import math
import re
import subprocess

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
COLD="4d6b6ce6f8828a2761f732a132f95cfdee8763e4:handoff/language-utility-v1/peer/"
WARM="043822603230d0141cc9ed166b3e53ca74cac868:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/COMPLETE.json"

def read(ref):
    return subprocess.check_output(["git","show",ref],cwd=ROOT)

def values(b,key):
    return [float(x) for x in re.findall(b'"'+key+b'"\\s*:\\s*([0-9.eE+-]+)',b)]

def main():
    src=json.loads((HERE.parent/"language_matched_cost/sources.json").read_bytes())
    check={}
    def cold(rel):
        ref=COLD+rel
        raw=read(ref)
        assert sha256(raw).hexdigest()==src[ref]["sha256"]
        check[ref]=sha256(raw).hexdigest()
        return raw
    data=cold("native-analysis.zip")
    z=ZipFile(BytesIO(data))
    arms={}
    for arm in ("registered_trig_r1","ordinary_kd"):
        name="W2-LU1-R1/"+arm+"/optimizer-steps.jsonl"
        jr=z.read(name)
        source=COLD+"native-analysis.zip!"+name
        assert sha256(jr).hexdigest()==src[source]["sha256"]
        check[source]=sha256(jr).hexdigest()
        rows=[json.loads(line) for line in jr.splitlines()]
        assert len(rows)==127 and all(r["values"]["optimizer_applied"] for r in rows)
        assert sum(r["values"]["valid_targets"] for r in rows)==32976
        val=values(cold("trials/"+arm+"/complete.json"),b"elapsed_wall_s")
        assert len(val)==28
        times=[r["wall_s"] for r in rows]
        arms[arm]=dict(useful_update_s=math.fsum(times),validation_s=math.fsum(val),sum_s=math.fsum(times+val))
    cold_outer=values(cold("evidence/observer.json"),b"cumulative_outer_wall_s")
    warm=read(WARM)
    check[WARM]=sha256(warm).hexdigest()
    warm_outer=values(warm,b"outer_wall_s")
    assert len(cold_outer)==len(warm_outer)==1
    clocks={"attributed_cold_pair":math.fsum(arm["sum_s"] for arm in arms.values()),
            "hypothetical_two_thirds_of_three_arm_cold_wall":cold_outer[0]*2/3,"actual_warm_two_arm_invocation":warm_outer[0]}
    ns=sorted({row["n_both"] for row in json.loads((HERE/"grid.json").read_bytes())["values"]})
    totals={str(n):{key:n*per/3600 for key,per in clocks.items()} for n in ns}
    return dict(data=check,arms=arms,device="RTX 4070 Laptop",actual_cold_three_arm_outer_s=cold_outer[0],paired_clock_s=clocks,
                projected_h_for_n_both=totals,actual_forecasts_executed=0)

if __name__=="__main__":
    print(json.dumps(main(),indent=2))
