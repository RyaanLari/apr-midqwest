"""Bind returned original distances, held logits archive hash, scalar and process receipts."""
import hashlib
import json
import struct
from check import raw, H, WD, BATCH

REF="7791c2ebb13f0f79b9eb40a3251bfbd1186be6f4"
BASE="handoff/language-minilm-v1/peer/w2-pred-geom-pre/"


def main():
    def fetch(n):return raw(REF,BASE+n)
    def sha(v):return hashlib.sha256(v).hexdigest()
    result=fetch("result.json");d=json.loads(result)
    exe=json.loads(fetch("EXECUTION.json"))
    outer=json.loads(fetch("outer.json"))
    assert outer==exe["outer"] and outer["exit_code"]==0 and outer["active_at_exit"]==0
    assert outer["outer_wall_s"]<120 and outer["peak_job_committed_bytes"]<2684354560 and outer["affinity_cpu"]==8
    assert exe["source_review_sha256"]=="855e936c03fc6a9fdb0c02e62f59b8908569fb41ebc74c504652dce43b1c7364"
    inventory=exe["local_file_inventory"];records={}
    for n in ["result.json"]+[f"batch-{i:03d}.json" for i in BATCH]:
        b=fetch(n)
        assert sha(b)==inventory[n]["sha256"] and len(b)==inventory[n]["bytes"]
        records[n]=sha(b)
    for n,b in zip(BATCH,d["distance_rows"],strict=True):assert json.loads(fetch(f"batch-{n:03d}.json"))==b
    scalar=json.loads(fetch("SINGLE-SCALAR.json"))
    assert [scalar[k] for k in ("batch","predictor_row_index","vocabulary_index","product_count","head_calls")]==[10,0,0,768,0]
    assert scalar["result_sha256"]==sha(result)=="6a7b6358827a8df4fba1bf8b50ed29ee08ec3417989e5213c8201b10ce134406"
    assert scalar["logits_archive_sha256"]==d["logits_archive_sha256"]==inventory["logits-fp32.npz"]["sha256"]
    assert scalar["batch_logits_sha256"]==d["distance_rows"][0]["teacher_logits_sha256"]
    assert scalar["predictor_key"]==d["distance_rows"][0]["identity"]["keys"][0]
    m=json.loads(raw(H,WD+"manifest.json"))
    mem=next(x for x in m["members"] if x["batch_index"]==10 and x["role"]=="teacher")
    assert scalar["hidden_fp32_row_sha256"]==mem["row_map"][0]["row_raw_sha256"]
    assert scalar["selected_member_sha256"]==mem["member_sha256"] and scalar["head_tensor_key"]==d["teacher"]["head_tensor_key"]=="wte.weight"
    assert struct.unpack("<f",bytes.fromhex(scalar["saved_fp32_bytes_hex"]))[0]==scalar["saved_fp32_logit"]
    delta=scalar["saved_fp32_logit"]-scalar["scalar_fp64_product_fsum"]
    assert delta==scalar["signed_saved_minus_fsum"] and abs(delta)==scalar["absolute_error"]
    return dict(originals=records,observed_source=REF,external_scalar_sha256=sha(fetch("SINGLE-SCALAR.json")),
        scalar=scalar["saved_fp32_logit"],peer_independent_fp64=scalar["scalar_fp64_product_fsum"],
        absolute_error=abs(delta),relative_error=abs(delta/scalar["scalar_fp64_product_fsum"]),
        outer_s=outer["outer_wall_s"],peak_commit_bytes=outer["peak_job_committed_bytes"],
        peer_retained_logits_sha256=d["logits_archive_sha256"],exit_code=0)


if __name__=="__main__": print(json.dumps(main(),sort_keys=True,indent=2))
