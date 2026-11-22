"""Compare producer fit captures to the independently registered MiniLM row calculation."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np
from oracle import row_oracle


REF="f0d6d4a3d6e05431d15a488e9c72fde116d2df69"


def main(raw):
    pkt=subprocess.check_output(["git","show",REF+":workstreams/classical_baselines/language_minilm/evidence.json"])
    data=json.loads(pkt)
    hashes={"manifest.json":data["manifest"],**data["raw_files"]}
    for name,rec in hashes.items():
        content=(raw/name).read_bytes()
        assert len(content)==rec["bytes"] and hashlib.sha256(content).hexdigest()==rec["sha256"]
    independent=json.loads(Path(__file__).with_name("calibration.json").read_bytes())
    outcomes=[]
    for row in independent["calibration"]:
        k=row["batch"]
        original=json.loads((raw/f"fit-b4-{k}.json").read_bytes())
        with np.load(raw/f"fit-b4-{k}.npz",allow_pickle=False) as a:
            st=a["student_qkv"].reshape(-1,1152)
            te=a["teacher_qkv"].reshape(-1,2304)
        assert st.shape[0]==te.shape[0]==len(row["positions"])
        value,_,queries=row_oracle(st,te)
        assert row["positions"]==original["anchor_positions"] and queries==row["query_occurrences"]
        assert row["mini_unreachable"]==original["raw_minilm_unused_params"]
        assert original["full_student_tensor_count"]==76 and original["full_student_param_count"]==30339456
        abs_v=abs(value-original["raw_minilm_value"])
        abs_rebuilt=abs(value-row["raw_mini_kl"])
        assert abs_v<1e-6 and abs_rebuilt<1e-6
        rr=abs(row["r1_times_four_param_l2"]/original["weighted_r1_grad_l2"]-1)
        mr=abs(row["raw_mini_param_l2"]/original["raw_minilm_grad_l2"]-1)
        assert max(rr,mr)<1e-5
        outcomes.append({"batch":k,"scalar_native_vs_raw_oracle_abs":abs_v,
                         "scalar_independent_model_vs_raw_oracle_abs":abs_rebuilt,
                         "r1_model_norm_relative":rr,"minilm_model_norm_relative":mr})
    return {"producer_final":REF,"producer_evidence_sha256":hashlib.sha256(pkt).hexdigest(),
            "raw_hashes_checked":len(hashes),"capture_comparisons":outcomes}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("raw",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    args.output.write_bytes((json.dumps(main(args.raw),indent=2)+"\n").encode())
