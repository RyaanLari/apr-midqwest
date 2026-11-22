"""Reject any non-allowlisted outbound record; publish only the result of the private replay."""
import math
from blind import PUBLIC_FIELDS, ROSTER_SHA, THRESHOLD_SHA, SCHEMA, number, require


def validate_public(data,t,expected_source):
    require(type(data) is dict and set(data)==PUBLIC_FIELDS)
    require(data["schema"]==SCHEMA and data["scope"]=="variance-only fixed 28-article panel")
    require(data["source_sha256"]==expected_source and data["roster_sha256"]==ROSTER_SHA and data["threshold_sha256"]==THRESHOLD_SHA)
    require(len(data["escrow_sha256"])==64 and all(c in "0123456789abcdef" for c in data["escrow_sha256"]))
    require(data["scope_verified"] is True)
    for field,required in {"complete_pairs":8,"complete_arms":16,"owners_per_arm":118080,"applied_per_arm":127}.items():
        require(type(data[field]) is int and data[field]==required)
    sd=number(data["sample_sd_nats"])
    require(type(data["empirical_zero_sd"]) is bool and data["empirical_zero_sd"]==(sd==0))
    require(number(data["sigma_upper90_nats"])==sd*t["pilot_sd_upper_factor"])
    n=next((r["n"] for r in t["thresholds"] if sd<=r["pilot_s_ceiling"]),None)
    require((data["n_required_within_cap"] is None if n is None else type(data["n_required_within_cap"]) is int and data["n_required_within_cap"]==n))
    wall=number(data["all_pilot_gpu_wall_s"])
    remaining=number(data["remaining_uncommitted_wave_s"])
    require(wall>0 and remaining<=14400)
    rate=max(150.,wall/8.)
    cap=min(10800.,remaining)
    required=None if n is None else n*rate
    require(number(data["reserved_s_per_confirmatory_pair"])==rate and number(data["available_confirmation_wall_s"])==cap)
    require(data["required_confirmation_wall_s"] is None if n is None else number(data["required_confirmation_wall_s"])==required)
    expected_count=n or 0
    if wall>1200:
        status="no_confirmation_pilot_exceeded_physical_cap"
        expected_count=0
    elif n is None:
        status="no_confirmation_required_n_exceeds_72"
    elif required>cap:
        status="no_confirmation_required_wall_exceeds_available"
        expected_count=0
    else:
        status="variance_and_wall_eligible_pending_signed_confirmation_release"
    require(type(data["confirmation_n"]) is int and data["confirmation_n"]==expected_count and data["status"]==status)
    return data
