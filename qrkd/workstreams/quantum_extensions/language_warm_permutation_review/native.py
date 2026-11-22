"""Check native fitting-only capture, assignment and same-assignment gate without model or evaluation."""
import json
import math
from statistics import median
from field_check import read_git, sha, summarize

RELEASE = "d1df09db02ecd31f89de3f3041f0d6edccf0fdab:handoff/language-minilm-v1/peer/w2-warm-perm-r1/fitting-bank/"
GATE = "380dd187c83e0dac4cea7a26d8dca1c6aac3aa7905e9717da206cefd711fb6fd"
PLAN = "5366face1726e8544e5512311011948083c79bf62fce9c2bb6ba04b4d5a13519"
BANK = "ad1de1c96e35a40b9b32e1f9de77b502bf21ad2fc9ee560edb835a30e31b8a8d"


def main():
    receipt = json.loads(read_git(RELEASE+"BANK-RETURN.json"))
    assert receipt["native_gate_sha256"] == GATE and not receipt["native_endpoint_existed_at_observation"]
    assert receipt["native_launch_pid"] == 21624
    data = {}
    for filename, metadata in receipt["receipt_bytes"].items():
        payload = read_git(RELEASE+filename)
        assert metadata["sha256"] == sha(payload) and len(payload) == metadata["bytes"]
        assert metadata["source_written_utc"] < receipt["first_charge_utc_if_observed"]
        data[filename] = json.loads(payload)
    plan = data["assignment-plan.json"]
    capture = data["aligned-teacher-capture.json"]
    same = data["same-assignment-fit-only.json"]
    bank = data["target-bank.json"]
    plan_sha = plan.pop("plan_sha256")
    assert sha(json.dumps(plan,sort_keys=True,separators=(",",":")).encode()) == plan_sha == PLAN == bank["plan_sha256"]
    assert capture["device"] == "cuda:0" and capture["teacher_fp16_dtype"] == "torch.float16"
    assert capture["teacher_forwards"] == 126 and capture["target_vectors"] == 127
    assert capture["student_forwards"] == capture["optimizer_attempts"] == capture["development_scores"] == 0
    magnitudes = []
    for p,c,r in zip(plan["rows"],capture["rows"],bank["rows"],strict=True):
        assert all(r[key] == val for key,val in p.items())
        assert c["logical_step"] == p["step"] and c["batch_sha256"] == p["batch_sha256"]
        assert c["relation_sha256"] == p["relation_sha256"] and c["vector_sha256"] == r["aligned_sha256"]
        assert c["source_pair_occurrences"] == r["pair_occurrences"]
        if r["pair_occurrences"]:
            assert c["teacher_forward"] and c["hidden_dtype"] == c["target_dtype"] == "torch.float32"
            assert r["first_B1_end"]-r["first_B1_start"] == 128
            d = [x-y for x,y in zip(r["aligned_values"],r["displaced_values"],strict=True)]
            assert d[0] == d[2]
            magnitudes.append(math.hypot(2*d[0],d[1],d[3]))
        else:
            assert c["logical_step"] == 164 and not c["teacher_forward"] and c["hidden_dtype"] is None
    assert sum(r["source_B1_owned_tokens"] for r in capture["rows"] if r["teacher_forward"]) == capture["owned_B1_positions_in_teacher_calls"] == 8151
    assert same["step"] == 128 and same["state_unchanged"] and same["scalar_uses_original_teacher_vector"]
    assert same["raw_scalar_error"] == same["signed_raw_hidden_vjp_max_error"] == same["full_parameter_weighted_vjp_max_error"] == 0
    assert same["active_raw_parameter_coordinates_compared"] == 30339456
    assert same["teacher_forwards"] == same["student_forwards"] == 1 and same["optimizer_updates"] == same["scored_targets"] == 0
    summary = summarize(read_git(RELEASE+"target-bank.json"), BANK)
    return dict(native_release=RELEASE,native_process=receipt["native_launch_pid"],hashes={p:meta["sha256"] for p,meta in receipt["receipt_bytes"].items()},
                native_outputs_before_first_charge=True,bank_check=summary,capture=f"126 FP16 teacher forwards returned FP32 final hidden and FP32 targets",
                actual_input_token_occurrences=126*128,capture_owned_first_window_positions=8151,capture_float32_hidden_bytes_per_window=128*768*4,
                capture_s=capture["elapsed_synchronized_wall_s"],capture_peak_gpu_bytes=capture["peak_gpu_bytes"],
                capture_baseline_gpu_bytes=capture["baseline_gpu_bytes"],capture_peak_minus_baseline={k:capture["peak_gpu_bytes"][k]-capture["baseline_gpu_bytes"][k] for k in capture["peak_gpu_bytes"]},
                same_graph=same,weight_four_same_student_unique_score_gradient_difference_l2={"count":len(magnitudes),"min":min(magnitudes),"median":median(magnitudes),"max":max(magnitudes),"rms":math.sqrt(math.fsum(x*x for x in magnitudes)/len(magnitudes))})


if __name__ == "__main__":
    print(json.dumps(main(),indent=2,allow_nan=False))
