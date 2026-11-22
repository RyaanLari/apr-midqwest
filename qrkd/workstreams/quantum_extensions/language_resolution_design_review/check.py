"""Independent paired-seed planning using a chi density integral and beta inversion."""
from pathlib import Path
import json
import math
import os
for k in ("OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
import psutil
from scipy.integrate import quad
from scipy.special import betaincinv, gammaln, ndtr, gammainc

ALPHA = .05
TARGET = .8
SD = (.0005, .001, .002, .005)
EFFECT = (math.log(1.9573/1.9547), math.log(1.9573/1.9515), .02)


def critical(n, one_tail=False):
    df = n-1
    x = betaincinv(df/2, .5, ALPHA*(2 if one_tail else 1))
    return math.sqrt(df*(1-x)/x)


def tails(n, effect, sigma, one_tail=False):
    df = n-1
    noncentral = -effect*math.sqrt(n)/sigma
    shift = critical(n,one_tail)/math.sqrt(df)
    logscale = (1-df/2)*math.log(2)-gammaln(df/2)
    def expectation(direction):
        def integrand(chi):
            if chi == 0 and df != 1:
                return 0.0
            logdensity = logscale - .5*chi**2
            if df != 1:
                logdensity += (df-1)*math.log(chi)
            return math.exp(logdensity)*ndtr(direction*noncentral-shift*chi)
        upper = math.sqrt(df)+15
        value,error = quad(integrand,0,upper,epsabs=3e-13,epsrel=3e-13,limit=190)
        assert error < 3e-11
        return value
    return expectation(-1),expectation(1)


def reach(predicate):
    n=2
    while not predicate(n):
        n+=1
        if n>2000:
            raise ValueError("Grid exceeded planning limit")
    return n


def design(effect, sigma):
    def power(n):
        return sum(tails(n,effect,sigma))
    def width(n):
        return critical(n)*sigma/math.sqrt(n)
    npow=reach(lambda n:power(n)>=TARGET)
    none=reach(lambda n:tails(n,effect,sigma,True)[0]>=TARGET)
    nwidth=reach(lambda n:width(n)<=effect/2)
    nmax=max(npow,nwidth)
    def prob_precision(n):
        # In normal pairs, S^2/sigma^2 ~ chi-square(df)/df.
        ratio=effect/2/width(n)
        return gammainc((n-1)/2,(n-1)*ratio*ratio/2)
    return dict(effect=effect,sd=sigma,n_power=npow,n_one_sided=none,n_width=nwidth,n_both=nmax,
                power_at_n=power(npow),power_previous=power(npow-1) if npow>2 else None,
                lower_upper_tail_at_n=tails(npow,effect,sigma),one_tail_power= tails(none,effect,sigma,True)[0],
                plugin_width=width(nwidth),previous_width=width(nwidth-1) if nwidth>2 else None,
                probability_realized_width_at_width_n=prob_precision(nwidth))


def main():
    psutil.Process().cpu_affinity([2])
    assert abs(critical(2)-math.tan(math.pi*(.5-ALPHA/2)))<2e-13
    for n in (2,3,5,12,50,128,250):
        a,b=tails(n,0,1)
        assert abs(a-.025)<1e-12 and abs(b-.025)<1e-12
    table=[design(e,s) for e in EFFECT for s in SD]
    return dict(unit="independent paired seed",alpha=ALPHA,test="two-sided t",power=TARGET,
                observed_variance_estimates=0,values=table)


if __name__=="__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
