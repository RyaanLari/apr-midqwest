"""Compare every peer-returned raw gradient coordinate against the explicit parity pullback."""
import argparse
from io import BytesIO
from verify import digest, inputs, json, loss, np, raw, psutil

FOLDER="workstreams/classical_baselines/language_noncommuting_reupload/measurement/"

def compare(rev):
    path=rev+":"+FOLDER
    original=raw(path+"result.json")
    stats=json.loads(original)
    binary=raw(path+"raw-gradients-fp64.npz")
    assert digest(binary)==stats["raw_gradient_archive_sha256"]
    grad=np.load(BytesIO(binary),allow_pickle=False)
    keys,data=inputs()
    maxerr={"candidate-weighted-vjp":0.,"candidate-signed-vjp":0.,"original-weighted-vjp":0.}
    n=0
    for idx in keys:
        s,t=data[idx,"student"],data[idx,"teacher"]
        _,a,b=loss(s,t,"candidate")
        _,c,_=loss(s,t,"original")
        for name,expected in zip(maxerr,(a,b,c),strict=True):
            key=f"batch{idx:03d}-{name}"
            actual=grad[key]
            assert actual.shape==expected.shape==(4,384) and actual.dtype==np.float64
            assert digest(actual.tobytes())==stats["raw_gradient_members"][key]["sha256"]
            maxerr[name]=max(maxerr[name],float(np.max(abs(actual-expected))))
            n+=actual.size
    assert len(grad.files)==18 and n==27648
    assert max(maxerr.values())<1e-10
    return dict(producer_sha256=digest(original),raw_archive_sha256=digest(binary),producer_result=rev,
                producer_decision=stats["decision"],coordinates=n,max_abs=maxerr)

if __name__=="__main__":
    psutil.Process().cpu_affinity([2])
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("result_git_commit")
    args=p.parse_args()
    print(json.dumps(compare(args.result_git_commit),indent=2,allow_nan=False))
