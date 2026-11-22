"""Check peer-signed compact membership and original clock records after a full stage closes."""
from pathlib import PurePosixPath
import math


def audit(release, pack, status, read, require):
    members=read(release["members_ref"],release["members_sha256"])
    outer=read(release["outer_ref"],release["outer_sha256"])
    stage=pack["stage"]
    require(members["compact_sha256"]==release["compact_sha256"] and
            members["manifest_sha256"]==pack["manifest_sha256"] and
            members["decision_lock_sha256"]==pack["lock_sha256"],"Member manifest mismatch")
    records=members["checked_members"]
    paths={row["path"]:row for row in records}
    require(len(paths)==len(records)==members["native_member_count"],"Repeated or missing original member")
    used=set()
    def take(tail, digest=None):
        matches=[p for p in paths if p==tail or p.endswith("/"+tail)]
        require(len(matches)==1,"Nonunique or missing "+tail)
        p=matches[0]
        require(p not in used and (digest is None or paths[p]["sha256"]==digest) and
                paths[p]["bytes"]>0,"Repeated member or SHA mismatch: "+p)
        used.add(p)
    take("public-status.json",release["status_sha256"])
    outer_name=PurePosixPath(members["manifest"]["jobs"][0]["outer"]).name
    take(outer_name,release["outer_sha256"])
    if stage=="confirmation":
        take("closing-index.json",pack["closing_index_sha256"][0])
    for p in pack["pairs"]:
        pre=f"seed-{p['master_seed']}/"
        take(pre+"seal.json",p["seal_sha256"])
        take(pre+"initial-state.json")
        for arm,item in p["arms"].items():
            take(pre+arm+"/complete.json",item["complete_sha256"])
            take(pre+arm+"/endpoint-0127.json",item["endpoint_sha256"])
            for j in range(28):
                take(pre+arm+f"/dev-step-0127/article-{j:02d}.json")
    require(used==set(paths),"Unexpected original member")
    job,=pack["jobs"]
    wall=outer
    for key in members["manifest"]["jobs"][0]["seconds_path"]:
        wall=wall[key]
    require(job["outer_sha256"]==release["outer_sha256"] and wall==job["outer_wall_s"],
            "Wrong original measured Job time")
    clocks={"original_inventory_members":len(used),"original_inventory_bytes":sum(m["bytes"] for m in records),
            "original_inventory_sha256":release["members_sha256"],"original_outer_sha256":release["outer_sha256"],
            "outer_wall_s":wall}
    if stage=="pilot":
        arms=status["sealed_arms"]
        lookup={(p["master_seed"],arm):(p["initialization_sha256"],a)
                for p in pack["pairs"] for arm,a in p["arms"].items()}
        require(len(lookup)==len(arms),"Pilot public arms incomplete")
        for a in arms:
            init,info=lookup.pop((a["seed"],a["arm"]))
            require((init,info["endpoint_sha256"],info["physical_attempts"])==
                    (a["initialization_sha256"],a["endpoint_sha256"],a["physical_attempts"]),
                    "Public pilot arm disagrees with compact")
        clocks["nested_stage_measurements_by_arm"]={}
        for name in pack["pairs"][0]["arms"]:
            chosen=[a for a in arms if a["arm"]==name]
            times={key:math.fsum(a[key] for a in chosen) for key in
                   ("fit_wall_s","evaluation_wall_s","summed_synchronized_update_wall_s","arm_wall_s")}
            peaks={key:max(a[key] for a in chosen) for key in
                   ("max_update_allocated_bytes","max_update_reserved_bytes",
                    "max_evaluation_allocated_bytes","max_evaluation_reserved_bytes")}
            clocks["nested_stage_measurements_by_arm"][name]={**times,**peaks}
    return clocks
