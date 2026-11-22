"""Standalone reconciliation of an eight-pair blinded dispersion and physical debit."""
import hashlib
import json
import math
from pathlib import Path
from functools import lru_cache

from scipy.optimize import brentq
from scipy.stats import chi2, t
from scipy.integrate import quad
from scipy.special import ndtr

from decision import M, UPPER_FACTOR, decide

HERE = Path(__file__).resolve().parent
BOARD_SHA256 = "e3b340a4942d4adb1a1265b914a5f4bff23a494e4b0a58ed3647c173f92e2c5b"


@lru_cache(maxsize=1)
def component_limits():
    raw = (HERE / "thresholds.json").read_bytes()
    assert hashlib.sha256(raw).hexdigest() == BOARD_SHA256
    rows = json.loads(raw)["thresholds"]
    early = []
    for n in range(2, 8):
        df = n - 1
        tcrit = t.ppf(.975, df)
        def residual(ncp):
            # Integrate over V=sqrt(chi-square_df) conditional on the random denominator.
            normalizer = 2**(1-df/2) / math.gamma(df/2)
            def integrand(v):
                boundary = tcrit*v/math.sqrt(df)
                tails = ndtr(ncp-boundary) + ndtr(-ncp-boundary)
                return normalizer * v**(df-1) * math.exp(-v*v/2) * tails
            return quad(integrand,0,math.inf,epsabs=2e-13,epsrel=2e-13)[0] - .80
        positive_root = brentq(residual, 0., 25., xtol=1e-12)
        early.append({"n":n, "sigma_ceiling_two_sided_power":float(M*math.sqrt(n)/positive_root),
                      "sigma_ceiling_width_assurance":float(M*math.sqrt(n)/(2*tcrit*math.sqrt(chi2.ppf(.8,df)/df)))})
    return rows, early + rows


def reconcile(s, pilot_wall, remaining):
    rows, all_rows = component_limits()
    result = decide(s, pilot_wall, remaining, rows)
    names = ("sigma_ceiling_two_sided_power", "sigma_ceiling_width_assurance")
    power_n, precision_n = (next((r["n"] for r in all_rows if s <= r[name]/UPPER_FACTOR), None) for name in names)
    joined = None if power_n is None or precision_n is None else max(8, power_n, precision_n)
    assert result["n_required_within_cap"] == joined
    return {**result, "power_required_n_2_to_72":power_n, "precision_required_n_2_to_72":precision_n,
            "pilot_used_for_efficacy":False, "pilot_pair_count":8}


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--sd",type=float); p.add_argument("--pilot-wall",type=float); p.add_argument("--remaining",type=float)
    p.add_argument("--selftest",action="store_true")
    a = p.parse_args()
    if a.selftest:
        rows,_ = component_limits()
        for r in rows:
            cut=r["pilot_s_ceiling"]
            for x in (math.nextafter(cut,0.),cut,math.nextafter(cut,math.inf)):
                reconcile(x,1000,12000)
        sample = [reconcile(x,800,12000) for x in (0.,.0005,.001,.002)]
        assert [(r["power_required_n_2_to_72"],r["precision_required_n_2_to_72"]) for r in sample] == [(2,2),(5,10),(14,29),(46,None)]
        print("195 boundary cases passed")
    else:
        if None in (a.sd,a.pilot_wall,a.remaining): p.error("Supply signed masked pilot SD and both physical clock readings")
        print(json.dumps(reconcile(a.sd,a.pilot_wall,a.remaining),indent=2))
