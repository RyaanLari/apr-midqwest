"""Account for a genuine interrupted fitting-only diagnostic without imputing missing gradients."""
from argparse import ArgumentParser
import json
from pathlib import Path
from field import BASE_PROBE, HERE, Records, STATES, blob, census, digest, require, rng_and_state, row_readout


def account(source, observer_ref):
    records=Records(source)
    ref=Path(observer_ref)
    obs_raw=ref.read_bytes() if ref.is_file() else blob(observer_ref)
    outer=json.loads(obs_raw)
    gate=records.get("gate.json")
    gate_hash=digest(records.raw("gate.json"))
    known=json.loads((HERE/"SOURCE-REVIEW.json").read_bytes())
    require(gate["execution_id"]==BASE_PROBE and gate["status"]=="authorized" and
            gate["source_sha256"]==known["source_sha256"] and gate["independent_review_sha256"]==
            digest((HERE/"SOURCE-REVIEW.json").read_bytes()) and outer["gate_sha256"]==gate_hash and
            not outer.get("synthetic",False),"Source or operating identity")
    tape=census()
    plan=[(p,s,w) for p in tape["population"] for s in STATES for w in tape["one_based_batches"]]
    meter=[json.loads(k) for k in records.raw("meter.jsonl").splitlines()]
    require(meter[0]["event"]=="measure_begin" and meter[0]["pid"]==outer["native_pid"] and
            meter[0]["gate_sha256"]==gate_hash,"Native/observer membership")
    terminal_events=[r for r in meter if r["event"]=="terminal"]
    require(not terminal_events or len(terminal_events)==1 and meter[-1]==terminal_events[0],"Terminal order")
    rows=meter[1:-1] if terminal_events else meter[1:]
    require(len(rows)<=48 and [r["event"] for r in rows]==
            (["paired_backprop_precharge","paired_backprop_complete"]*24)[:len(rows)],"Meter order")
    charged=(len(rows)+1)//2
    completed=len(rows)//2
    valid=[]
    for i,m in enumerate(rows[::2]):
        p,state,w=plan[i]
        seed=p["master_seed"]
        require((m["seed"],m["state"],m["step_one_based"],m["owned_targets_per_route"],m["index"],
                 m["physical_full_batch_presentations"],m["applied_updates"])==
                (seed,state,w["step"],w["owned_targets"],i+1,2,0),"Out-of-scope precharge")
        if i>=completed:
            continue
        state_meta=records.get(f"state-{seed}-{state}.json")
        rng_and_state(state_meta,p,state)
        tag=f"probe-{seed}-{state}-{w['step']:03}.json"
        raw=records.raw(tag)
        r=json.loads(raw)
        end=rows[2*i+1]
        require(digest(raw)==end["sha256"] and end["index"]==i+1 and end["applied_updates"]==0 and
                (r["seed"],r["state"],r["step_one_based"])==(seed,state,w["step"]),"Incomplete or changed saved field")
        valid.append({"seed":seed,"state":state,"step":w["step"],**row_readout(r,w,state_meta)})
    terminal=None
    if terminal_events:
        terminal=records.get("terminal.json")
        require(terminal["status"] in ("partial","failed") and terminal["gate_sha256"]==gate_hash and
                terminal["source_sha256"]==known["source_sha256"] and terminal["paired_probes"]==completed and
                terminal["physical_fit_target_presentations_precharged"]==sum(2*w["owned_targets"] for _,_,w in plan[:charged]) and
                terminal["applied_updates"]==terminal["development_scores_read"]==0,"Incomplete terminal")
    active=outer.get("active_at_exit",outer.get("job_active_processes_at_exit"))
    require(active==0 and outer["elapsed_process_s"]>0,"Final signed OS observer")
    return dict(execution_id=BASE_PROBE,received_status=terminal["status"] if terminal else "no_native_terminal",
                original_error=terminal["error"] if terminal else None,thermal_or_oom_inference=None,
                physical_seconds=outer["elapsed_process_s"],exit_code=outer["exit_code"],timeout=outer["hard_timeout"],
                observer_sha256=digest(obs_raw),gate_sha256=gate_hash,precharged=charged,verified_cells=completed,
                missing_cells=24-completed,verified_measurements=valid,
                constraint="Only immutable completed cells are measurements. No missing gradients, costs or arm effects are imputed.")


if __name__=="__main__":
    parser=ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("observer")
    args=parser.parse_args()
    print(json.dumps(account(args.source,args.observer),indent=2,allow_nan=False))
