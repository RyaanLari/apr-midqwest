"""Stdlib-only math, completeness and direction-free release for W2-SMALL-R1-P8."""
from fractions import Fraction
import hashlib
import json
import math

STUDY="W2-SMALL-R1-P8"
SCHEMA=STUDY+"-masked-variance-v1"
ROSTER_SHA="a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0"
THRESHOLD_SHA="e3b340a4942d4adb1a1265b914a5f4bff23a494e4b0a58ed3647c173f92e2c5b"
REFERENCE_SHA="0572461a498bf63319b73dbccc7898cf98ad1c932f5e92c85a4fc8c7bb0efdcf"
TAPE="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
PANEL="3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
ARMS=("ordinary_kd","row_l2_sparse_r1")
PRIOR=737.7542274000589
PUBLIC_FIELDS={"schema","scope","status","source_sha256","roster_sha256","threshold_sha256","escrow_sha256",
 "complete_pairs","complete_arms","owners_per_arm","applied_per_arm","scope_verified","sample_sd_nats",
 "sigma_upper90_nats","empirical_zero_sd","n_required_within_cap","confirmation_n","all_pilot_gpu_wall_s",
 "remaining_uncommitted_wave_s","reserved_s_per_confirmatory_pair","required_confirmation_wall_s","available_confirmation_wall_s"}


class Invalid(Exception):
    """Public handlers return one generic diagnostic regardless of sensitive source values."""


def require(ok):
    if not ok:
        raise Invalid()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(x):
    return json.dumps(x,sort_keys=True,separators=(",",":"),allow_nan=False).encode("utf8")


def no_duplicate(items):
    out={}
    for k,v in items:
        require(k not in out)
        out[k]=v
    return out


def decode(raw):
    return json.loads(raw,object_pairs_hook=no_duplicate,parse_constant=lambda _:require(False))


def known(raw,expected):
    require(sha(raw)==expected)
    return decode(raw)


def number(x):
    require(type(x) in (int,float) and math.isfinite(x) and x>=0)
    return float(x)


def endpoint(record,arm,reference):
    """Return the exact sum of archived binary64 article totals after replaying native ownership."""
    require(record["arm"]==arm and record["step"]==127 and record["owned_targets"]==118080)
    rows=record["articles"]
    require(len(rows)==len(reference["articles"])==28)
    total=Fraction()
    numbers=[]
    for row,expected in zip(rows,reference["articles"],strict=True):
        if "per_article" in row:
            result=row["per_article"]
        else:
            # Native evaluate_articles returns the same document-level scorer fields inline.
            result=row
        require(row["article_id"]==expected["id"] and row["dev_ids_sha256"]==expected["ids"]==PANEL)
        require(result["valid_tokens"]==expected["owned"] and result["owned_key_sha256"]==expected["keys"])
        require(result["nll_precision"]=="float64")
        require(result["attention_execution"]=="independent right-padded public causal rows")
        doc,=result["documents"]
        require(doc["id"]==expected["id"] and doc["owned_targets"]==expected["owned"])
        value=number(result["total_nll"])
        # Window-level fsum rounds each subtotal. The flat token fsum is authoritative.
        window_total=number(doc["nll_sum"])
        require(value==window_total or math.nextafter(value,window_total)==window_total)
        if "mean_nll" in result:
            require(math.isclose(number(result["mean_nll"]),value/expected["owned"],rel_tol=4e-14,abs_tol=2e-15))
        total+=Fraction.from_float(value)
        numbers.append(value)
    require(math.isclose(number(record["nll_sum"]),math.fsum(numbers),rel_tol=4e-14,abs_tol=2e-12))
    if "mean_nll" in record:
        require(math.isclose(number(record["mean_nll"]),float(total/118080),rel_tol=4e-14,abs_tol=2e-15))
    return total


def dispersion(pairs):
    """Pairwise contrasts make variance invariant to the unknown pilot mean and global arm swap."""
    require(len(pairs)==8)
    values=[(candidate-ordinary)/118080 for ordinary,candidate in pairs]
    squared=sum((x-y)**2 for j,x in enumerate(values) for y in values[:j])/56
    require(isinstance(squared,Fraction))
    return math.sqrt(float(squared))


def lock(s, thresholds, pilot_wall, prior, other_reserved):
    s=number(s)
    wall=number(pilot_wall)
    prior=number(prior)
    other_reserved=number(other_reserved)
    require(wall>0 and prior>=PRIOR and prior+wall+other_reserved<=14400)
    physical=14400-prior-wall-other_reserved
    avail=min(10800.,physical)
    reserve=max(150.,wall/8.)
    n=next((row["n"] for row in thresholds["thresholds"] if s<=row["pilot_s_ceiling"]),None)
    required=n*reserve if n else None
    if wall>1200:
        status="no_confirmation_pilot_exceeded_physical_cap"
    elif n is None:
        status="no_confirmation_required_n_exceeds_72"
    elif required>avail:
        status="no_confirmation_required_wall_exceeds_available"
    else:
        status="variance_and_wall_eligible_pending_signed_confirmation_release"
    return dict(status=status,sample_sd_nats=s,sigma_upper90_nats=s*thresholds["pilot_sd_upper_factor"],
                empirical_zero_sd=s==0,n_required_within_cap=n,confirmation_n=n if status.startswith("variance_and_wall_eligible") else 0,
                all_pilot_gpu_wall_s=wall,remaining_uncommitted_wave_s=physical,reserved_s_per_confirmatory_pair=reserve,
                required_confirmation_wall_s=required,available_confirmation_wall_s=avail)


def blind_release(pairs, threshold, provenance, meter):
    require(len(pairs)==8 and set(provenance)=={"source_sha256","escrow_sha256"})
    require(all(type(h) is str and len(h)==64 and all(c in "0123456789abcdef" for c in h) for h in provenance.values()))
    out=dict(schema=SCHEMA,scope="variance-only fixed 28-article panel",**provenance,roster_sha256=ROSTER_SHA,
             threshold_sha256=THRESHOLD_SHA,complete_pairs=8,complete_arms=16,owners_per_arm=118080,applied_per_arm=127,scope_verified=True,
             **lock(dispersion(pairs),threshold,**meter))
    require(set(out)==PUBLIC_FIELDS)
    return out
