"""Make a strictly local charge projection for the receiver from the original external Job files."""
import argparse
from pathlib import Path
from blind import PRIOR, STUDY, decode, number, require, sha
from custody import Escrow, write_once


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for field in ("escrow-root","outer-job","process","gate-sha256","meter"):
        parser.add_argument("--"+field,required=True)
    parser.add_argument("--non-pilot-wave-charged-s",type=float,required=True)
    parser.add_argument("--other-outstanding-reservations-s",type=float,required=True)
    a=parser.parse_args()
    try:
        require(Path(a.meter).resolve().is_relative_to(Path(a.escrow_root).resolve().parent))
        store=Escrow(a.escrow_root)
        gate=store.json("gate.json",a.gate_sha256)
        status=store.read("public-status.json");head=decode(status)
        ob=Path(a.outer_job).read_bytes();pr=Path(a.process).read_bytes();job=decode(ob);process=decode(pr)
        prior=number(a.non_pilot_wave_charged_s);other=number(a.other_outstanding_reservations_s)
        require(prior>=gate["prior_wave_outer_gpu_s"]==PRIOR and head["status"]=="complete" and gate["max_invocations"]==1)
        require(head["pid"]==process["native_pid"] and head["gate_sha256"]==process["gate_sha256"]==job["gate_sha256"]==a.gate_sha256)
        value=dict(schema=STUDY+"-charge-v1",gate_sha256=a.gate_sha256,native_pid=head["pid"],native_status_sha256=sha(status),
                   outer_job_sha256=sha(ob),process_sha256=sha(pr),process_exit_code=job["exit_code"],all_pilot_invocations=1,complete=True,
                   all_pilot_gpu_wall_s=number(job["elapsed_process_s"]),non_pilot_wave_charged_s=prior,other_outstanding_reservations_s=other)
        write_once(Path(a.meter),value)
        # This single local machine-to-machine hash stays on CPU2 and is never a peer output.
        print(sha(Path(a.meter).read_bytes()))
        return 0
    except Exception:
        print("no_charge_projection")
        return 2

if __name__=="__main__":
    raise SystemExit(main())
