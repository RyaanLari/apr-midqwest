"""Bind two separately scoped recommendations to the final producer and independent measurements."""
import argparse
from datetime import datetime,timezone
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
CHECK="f138c2367c81819328db328e9e50fe4faf729f88"
MEAS="workstreams/reproduction/shot002_review/measurements.json"
REPORT="workstreams/reproduction/reports/SHOT-002_review_R1_20261122.md"
PROTO="workstreams/reproduction/shot002_review/PROTOCOL.md"

def blob(version,file):return subprocess.check_output(["git","show",f"{version}:{file}"],cwd=ROOT)
def h(data):return hashlib.sha256(data).hexdigest()
def sign(producer,measurement,assets):
    x=json.loads(blob(measurement,MEAS))
    if [(x["domains"][d]["fits"],x["domains"][d]["updates"]) for d in ("mnist","wikitext")]!=[(112,14336),(36,288)]:
        raise ValueError("Incomplete independently audited study")
    for domain,expected in (("mnist",[16384,262144]),("wikitext",[64,1024,4096,16384,65536])):
        eq=[int(c["arm"].split("_")[1]) for c in x["domains"][domain]["contrasts"] if c["simultaneous"]
            and c["simultaneous"]["interpretation"]=="equivalent"]
        if eq!=expected:raise ValueError("Reviewed q-specific conclusions differ")
    refs=[{"path":f,"sha256":h(blob(producer,f))} for f in assets]
    refs += [{"path":f,"sha256":h(blob(measurement,f))} for f in (MEAS,REPORT,PROTO)]
    common={"schema_version":"1.0","is_template":False,"decision":"accept",
       "producer_id":"01a20188-8adf-7962-964e-10b5ba767bea",
       "reviewer_id":"01a20188-2cce-7e81-8618-62c82476ec7f",
       "reviewed_at":datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
       "producer_commit":producer,"review_check_commit":CHECK,"review_measurements_commit":measurement,
       "checks_performed":[
        "Authenticated every raw domain-manifest payload and each of 148 checkpoint receipts, reconstructed all archive model fingerprints and native Adam step counters for 14,624 optimizer updates, and rederived both endpoint setting counts from every actual pair tape.",
        "Replayed all 408 optimizer updates in six preregistered models, using a separately written optimizer loop. All stepwise relation and base losses, first sampled/true gradient and Adam displacement comparisons, final model hashes and development numerators/denominators agreed.",
        "Computed 48 primary/control/cache paired contrasts from raw student outcomes and independently checked the five-dose Bonferroni intervals, orientations, nominal paired baselines and both-sided margins.",
        "Derived the one-wire Bloch observable and both endpoint Jacobians independently. Repeated/self-pair finite difference and ideal VJP checks passed. Verified moment-matched Gaussian and binomial sample mean/variance with 4,096 synthetic independent measurements and 5,120 conditional gradient replicates on genuine starting states.",
        "Replayed 12 real cache-policy minibatch updates, checked teacher semantic-key invalidation, exact stale-cotangent recycling despite student angle drift, fresh target-only student gradients and both-sided shot charges."],
       "limitations":[
        "All observations are ideal QPU count simulations on CPU, without physical shots, device noise, calibration, scheduling and measurement latency.",
        "MNIST uses eight fixed paired seeds with 128 steps on 8,192 fit/2,048 development examples. WikiText-2 has three paired seeds, eight updates, 368 fit and 552 development targets. Both evaluate train-derived development cohorts on one teacher and one first-wire R1 relation.",
        "The independent training loop shares the frozen workload and sampled estimator library with the producer. A separate closed-form oracle and finite-difference checks audit those shared dependencies. Reviewer previously implemented the shared vision model reconstruction and independently reviewed APX-002.",
        "Budget equivalence concerns the exact relation endpoint. A minimum necessary shot or SNR threshold, improved distillation versus the ordinary anchor, and transfer beyond these cohorts remain unresolved."],
       "evidence":refs}
    for target,kind,status,scope in (("SHOT-002","task","accepted",
       "Completed paired learning/cost and Gaussian/cache controls at the 10 registered domain-specific dose cells on two development workloads."),
       ("F02","question","supported",
       "Dose-specific learning resolution, first-update signal quality and conditional costs for the simulated first-wire HS R1 relation in the frozen MNIST and short WikiText workloads. The measured support is limited to tested quotas and endpoints.")):
        record={**common,"review_id":f"{target}-reproduction-R1-20261122","target":{"kind":kind,"id":target},
            "recommended_status":status,"scope":scope,"findings":[
            "MNIST physical q16,384 and q262,144 met the two-sided one-percentage-point endpoint margin. q65,536 met the one-sided criterion only. q64 and q1,024 had wider intervals. The result is nonmonotonic at the registered finite sample size.",
            "All five WikiText quotas met the two-sided .02 nat/target margin on 552 development tokens. At q64 the paired benefit was −0.000412 nats/target with simultaneous interval [−0.000530, −0.000294].",
            "On seed 104759 MNIST the conditional grouped-angle gradient SNR rose across the five physical quotas from 2.78 to 185.93. WikiText rose from 2.73 to 89.84. High local SNR alone did not determine endpoint equivalence.",
            "Every nominal MNIST physical-minus-Gaussian interval included zero. Target-only teacher reuse genuinely saved settings. Student snapshot reuse reused an obsolete cotangent; its four-seed cache contrast with cold measurement was −0.317 percentage points [−0.638,+0.003]."]}
        (HERE/(target+"-REVIEW.json")).write_bytes((json.dumps(record,indent=2,ensure_ascii=False)+"\n").encode())
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--producer",required=True);p.add_argument("--measurements",required=True)
    p.add_argument("assets",nargs="+");a=p.parse_args();sign(a.producer,a.measurements,a.assets)
