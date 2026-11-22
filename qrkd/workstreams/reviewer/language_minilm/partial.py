"""Check original MiniLM fault evidence without training or development scoring."""
import argparse
from hashlib import sha256
import io
import json
import math
from pathlib import Path
import subprocess
import zipfile

from native_fit import audit
from native_journals import source_tape


PEER="30b0ccb88bf11847a1c96c285fcd9e4027ff289f:handoff/language-minilm-v1/peer/"


def read(name):
    return subprocess.check_output(["git","show",PEER+name])


def main(root):
    packet=json.loads(read("PARTIAL.json"))
    meta=json.loads(read("NATIVE-ANALYSIS.json"))
    archive=read("native-analysis.zip")
    assert sha256(archive).hexdigest()==meta["archive_sha256"]=="c9d89302d65a0174d88d8dc2e428a5592ecb23c0c95704ffac734c05707c119a"
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        assert len(z.namelist())==len(set(z.namelist()))==9
        for n in z.namelist():
            raw=z.read(n)
            assert meta["members"][n]=={"sha256":sha256(raw).hexdigest(),"bytes":len(raw)}
        def json_read(p):
            return json.loads(z.read("W2-MINILM1/"+p))
        def journal(p):
            return list(map(json.loads,z.read("W2-MINILM1/"+p).splitlines()))
        gate=json_read("gate.json")
        identity=json_read("identity.json")
        cal=json_read("calibration.json")
        assert journal("calibration-anchors.jsonl")==cal["anchors"]
        assert sha256(z.read("W2-MINILM1/calibration.json")).hexdigest()==identity["calibration_file_sha256"]
        assert identity["fit_tape_sha256"]=="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
        assert identity["student_initialization_sha256"]==cal["init_sha256"]
        assert identity["teacher_tensor_sha256"]=="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
        assert identity["coefficient"]==cal["coefficient"]
        assert json.loads(z.read("W2-LU1-R1/compiled-plan.json"))["seed"]==209837
        rows=journal("causal_minilm/optimizer-steps.jsonl")
        logs=journal("budget.jsonl")
        prefix=audit(root,gate,cal,rows,prefix=45)
        assert [r["event"] for r in logs]==["launch"]+["update_attempt"]*46+["exit"]
        assert logs[-1]["status"]=="failed" and logs[-1]["evaluation_target_reserve"]==0
        assert all(r["values"]["scale_before"]==r["values"]["scale_after"]==65536 for r in rows)
        assert all(r["charged_global_attempt"]==e["global_attempt"] and r["step"]==e["logical_step"]
                   and r["values"]["valid_targets"]==e["expected_owned_targets"] for r,e in zip(rows,logs[1:46],strict=True))
        assert logs[-2]["logical_step"]==46 and logs[-2]["expected_owned_targets"]==256
        unclosed=logs[-2]
    tape=source_tape(root)
    checkpoint=packet["retained_checkpoint"]
    saved=checkpoint["step"]
    assert saved==32 and checkpoint["owned_training_targets"]==sum(n for n,_ in tape[:saved])==8365
    assert checkpoint["sha256"]=="25a7853169fa0632bdada65613c172490dc644282db4bfa9ea94bd138ff0c147"
    assert packet["native_endpoint_count"]==packet["native_scored_article_count"]==0 and packet["development_mean_nll"] is None
    cpu=json.loads(Path(__file__).with_name("calibration.json").read_bytes())
    ratio=cal["coefficient"]/cpu["calibration_lambda_cpu_fp32"]
    return {"partial_ref":PEER.split(":")[0],"archive_sha256":meta["archive_sha256"],"members":9,
            "prefix":prefix,"gpu_vs_cpu_calibration_ratio":ratio,"calibration_wall_s":cal["synchronized_calibration_wall_s"],
            "original_exit_clock":packet["supervision"],"native_checkpoint_attestation":checkpoint,
            "scale_on_all_45_logged_steps":65536,"missing_constraint":"No scalar or optimizer/scale postcondition at attempt 46 was persisted.",
            "unclosed_charge":unclosed,"step46_keys":tape[45][1],"original_charged_tokens":sum(n for n,_ in tape[:46]),
            "original_successful_tokens":sum(n for n,_ in tape[:45]),"replayed_prefix_tokens_from_saved_step":sum(n for n,_ in tape[saved:45]),
            "remaining_distinct_fit_tokens":sum(n for n,_ in tape[45:]),"score_calls":0}


if __name__=="__main__":
    a=argparse.ArgumentParser()
    a.add_argument("root",type=Path)
    a.add_argument("output",type=Path)
    args=a.parse_args()
    args.output.write_bytes((json.dumps(main(args.root),indent=2)+"\n").encode())
