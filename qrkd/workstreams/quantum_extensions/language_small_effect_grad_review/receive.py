"""Verify every pinned return member, bind the Windows Job, and emit the fitting-only review."""
from io import BytesIO
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile

from field import ALL, GRAD, STATES, blob, digest, physical, require, validate

SOURCE="4e070daa0ef220940025621ee5d0f8a148c52d7a:handoff/language-small-effect-v1/peer/device/p8-grad/return/"
ARCHIVE="9cc8eeb8f82ad9a9cabc5d56abfd2ef452d66d77281d65614b227b97d3b667af"
OBSERVER="2025629a806836158e2f2473b69d59ccbdb6f2c0b336afd8520e4158b8877374"


def receive():
    contract=json.loads(blob(SOURCE+"RETURN.json"))
    raw=blob(SOURCE+"native-receipts.zip")
    require(digest(raw)==contract["archive"]["sha256"]==ARCHIVE and
            len(raw)==contract["archive"]["bytes"]==274601,"Return archive")
    hashes={}
    with ZipFile(BytesIO(raw)) as z:
        require(len(z.namelist())==len(set(z.namelist()))==len(contract["archive_members"])==43 and
                set(z.namelist())==set(contract["archive_members"]),"Archive members")
        for name,meta in contract["archive_members"].items():
            member=z.read(name)
            require(meta=={"sha256":digest(member),"bytes":len(member)},"Stored member or size")
            hashes[name]=digest(member)
        for name in ("observer.json","PROCESS.json","result.json"):
            loc,=[k for k in z.namelist() if k.endswith("/"+name)]
            require(z.read(loc)==blob(SOURCE+name),"External and archived operating receipts differ")
        gate=blob("36f1668d3ef203518e47b19e7a8df03163e2602e:research/protocols/W2-SMALL-R1-P8-GRAD-gate.json")
        require(z.read("W2-SMALL-R1-P8-GRAD/gate.json")==gate,"Authorized gate bytes")
        amp_scales=set()
        tensor_flags=set()
        r1_nonzeros_by_leaf={}
        for name in z.namelist():
            if "/probe-" not in name:
                continue
            row=json.loads(z.read(name))
            for key in ("ordinary_amp","combined_amp"):
                amp_scales.add(row[key]["native_scale_before"]["scale"])
                tensor_flags.add((row[key]["scaled"]["finite_tensors"],
                                  row[key]["unscaled"]["finite_tensors"],row[key]["would_apply"]))
            for k,grp in row[GRAD].items():
                r1_nonzeros_by_leaf.setdefault(k,[]).append(grp["nonzero_relation_coords"])
    output=validate(SOURCE+"native-receipts.zip")
    resource=physical(output,SOURCE+"observer.json")
    obs=json.loads(blob(SOURCE+"observer.json"))
    process=json.loads(blob(SOURCE+"PROCESS.json"))
    require(resource["observer_sha256"]==OBSERVER and obs["gate_sha256"]==process["gate_sha256"]==digest(gate)
            and obs["native_pid"]==process["native_pid"]==output["native_pid"] and
            obs["matched_argv"] and process["matched_argv"] and obs["native_pid"]!=obs["launcher_pid"]
            and obs["wall_cap_s"]==180 and obs["synthetic"] is False and obs["kill_on_close"]
            and not obs["monitor_error"] and process["cpu_affinity"]==obs["native_cpu_affinity"]==[4],
            "Registered observer provenance")
    rows=output["cells"]
    def residual_ratio(r):
        return r["direct_minus_composed_over_base"]/r["weighted_relation_to_ordinary"]
    residual_by_state={arm:median(residual_ratio(r) for r in rows if r["state"]==arm) for arm in STATES}
    indexed={(r["seed"],r["state"],r["step"]):r for r in rows}
    change={key:{"below":0,"equal":0,"above":0,"above_rows":[]} for key in
            ("weighted_relation_to_ordinary","adam_relative_displacement")}
    for key,counts in change.items():
        for (seed,arm,i),r in indexed.items():
            if arm=="cold":
                continue
            cold=indexed[seed,"cold",i][key]
            side="below" if r[key]<cold else "above" if r[key]>cold else "equal"
            counts[side]+=1
            if side=="above":
                counts["above_rows"].append([seed,arm,i])
    output.update(independent_reviewer="01a20189-12d0-75f3-a894-5fa9936f6738",
                  original_field_validator_commit="a992d004c2ff592a9ba39b87823ae90cb634e308",
                  terminal_ref=SOURCE, archive_sha256=ARCHIVE, archive_members_sha256=hashes,
                  operating={**resource,"whole_job_peak_commit_bytes":obs["peak_job_memory_bytes"],
                             "peak_process_commit_bytes":obs["peak_process_memory_bytes"],
                             "native_affinity":process["cpu_affinity"],"launcher_pid":process["launcher_pid"],
                             "controller_pid":obs["controller_pid"]},
                  observed_native_scales=sorted(amp_scales),native_scaled_unscaled_tensors_and_would_apply=sorted(tensor_flags),
                  connected_isolated_tensors=sorted({76-len(r["disconnected"]) for r in rows}),
                  distinct_state_batch_comparisons=24,leaf_count=39,nested_blocks=6,
                  per_group_minimum_maximum_nonzero_sites={k:[min(v),max(v)] for k,v in r1_nonzeros_by_leaf.items()},
                  median_native_combination_residual_over_weighted_auxiliary=residual_by_state,
                  endpoint_vs_own_cold=change,
                  scope="Native aggregate replay, exact member checks and independent reconstruction of norms, cosines, residuals and their partitions. Coordinate arrays, original model weights and moment payloads stayed on the device owner's machine; they were authenticated and used by signed source. No learning endpoint used.")
    return output


if __name__=="__main__":
    print(json.dumps(receive(),indent=2,allow_nan=False))
