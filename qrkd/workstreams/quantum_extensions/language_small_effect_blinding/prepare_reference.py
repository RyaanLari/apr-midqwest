"""Build a portable score-free reference from earlier public owner receipts and the frozen sizing law."""
import hashlib
import json
import math
from pathlib import Path
import subprocess
from scipy.special import betaincinv, gammaincinv
from scipy.stats import nct

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
M=math.log(1.9573/1.9547)
E="043822603230d0141cc9ed166b3e53ca74cac868:handoff/language-utility-v1/peer/trials/ordinary_kd/complete.json"
P="043822603230d0141cc9ed166b3e53ca74cac868:handoff/language-utility-v1/runner/compiled-plan.json"
def get(rev,digest):
    b=subprocess.check_output(["git","show",rev],cwd=ROOT)
    assert hashlib.sha256(b).hexdigest()==digest
    return json.loads(b)
def reference():
    prior=get(E,"47358b6c2061c2f82f2d1ceef65a4cc0571cc59988525934a8d021fdd217c5a3")
    plan=get(P,"f3aa4eac6ff5dfa945215dee18e6523ca5995f0d5b5b5b40c049e55b86ab6315")
    ep,=prior["endpoints"]
    owners=[]
    for native,src in zip(ep["articles"],plan["development"]["articles"],strict=True):
        s=native["per_article"]
        assert src["document_id"]==native["article_id"] and s["valid_tokens"]==src["owned_targets"]
        owners.append({"id":native["article_id"],"owned":s["valid_tokens"],"keys":s["owned_key_sha256"],"ids":native["dev_ids_sha256"]})
    upper=math.sqrt(7/(2*gammaincinv(3.5,.10)))
    ceilings=[]
    for n in range(8,73):
        df=n-1
        y=betaincinv(df/2,.5,.05)
        crit=math.sqrt(df*(1-y)/y)
        chi80=2*gammaincinv(df/2,.80)
        sigma=(M/2)*math.sqrt(n*df)/(crit*math.sqrt(chi80))
        nc=math.sqrt(n)*M/sigma
        probability=nct.sf(crit,df,nc)+nct.cdf(-crit,df,nc)
        # Both tests are monotone in S; the width rule is stricter at every eligible n.
        assert probability>.8
        ceilings.append((sigma/upper).hex())
    return dict(effect=M,upper=upper,owner=plan["development"]["ownership_sha256"],tape=plan["workload"]["paired_endpoints"]["127"]["window_tape_sha256"],
                articles=owners,sample_sd_ceiling_hex=ceilings,minimum=8,maximum=72)
if __name__=="__main__":
    print(json.dumps(reference(),indent=2,allow_nan=False))
