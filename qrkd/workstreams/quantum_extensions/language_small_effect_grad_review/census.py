"""Build a fitting-only manifest independent of gradient source and returned measurements."""
from hashlib import sha256
import json
import subprocess
from pathlib import Path

PEER = "31a0eb59cbbc38afcc5d1327a93ef82d2b8d2734:handoff/"
STATUS = "a5b959a64123d3cccdf5e2bd74ed76523183980c:handoff/language-small-effect-v1/peer/audit/postlock-pilot/public-status.json"
STATUS_SHA = "d5f82c83276f15fa01068d7badaf5cabc7bcc263b27185cac14d87a089541c9b"
WITNESS = "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791"
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
TEACHER = "50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
FOUR = (1,43,85,127)


def checked(ref, digest):
    b = subprocess.check_output(["git","show",ref])
    assert sha256(b).hexdigest() == digest
    return json.loads(b)


def census():
    status = checked(STATUS,STATUS_SHA)
    roster = checked(PEER+"language-small-effect-v1/roster.json","a6f7507c510a23a6e02b6337b37d87564b42e812022fa0f8c583b8346cd49ba0")
    init = checked("fa34bb2:workstreams/tensor_networks/language_small_effect_roster/initialization.json",
                   "f91bcd06ccaa3c6f6dc874f30e6475108240ec369d5165e60274113fba4d45a4")
    wit = checked(PEER+"language-pair-coverage-v1/gmatch/runner/training-witness.json",WITNESS)
    assert status["status"] == "complete" and wit["native_tape_sha256"] == TAPE
    assert [r["master_seed"] for r in roster["pilot"][:2]] == [1109163036,1459189960]
    sources = []
    for i, r in enumerate(roster["pilot"][:2]):
        arms = status["sealed_arms"][2*i:2*i+2]
        assert [x["arm"] for x in arms] == r["arm_order"]
        assert all(a["teacher_sha256"] == TEACHER and a["scientific_updates"] == 127
                   and a["seed"] == r["master_seed"] == init["rows"][i]["master_seed"]
                   and a["initialization_sha256"] == init["rows"][i]["native_student_tensor_sha256"]
                   and a["verified_amp_skips"] == 0 for a in arms)
        sources.append(dict(master_seed=r["master_seed"], initial_seed=r["initialization_seed"],
                            dropout_seed=r["dropout_seed"],cold_sha256=arms[0]["initialization_sha256"],
                            cold_cpu_rng_sha256=init["rows"][i]["native_cpu_rng_sha256_after_paired_dropout_seed"],
                            final_checkpoints={a["arm"]:{"sha256":a["checkpoint_sha256"],"bytes":a["checkpoint_bytes"]} for a in arms}))
    steps = [wit["steps"][k-1] for k in FOUR]
    assert [s["step"] for s in steps] == list(FOUR)
    assert [s["owned_targets"] for s in steps] == [319,256,256,256]
    assert [s["pair_occurrences"] for s in steps] == [4]*4
    h = 384
    groups = {"token_embedding_and_tied_head":[1,50257*h],"position_embedding":[1,1024*h]}
    groups.update({f"block_{i}":[12,12*h*h+13*h] for i in range(6)})
    groups["final_layer_norm"] = [2,2*h]
    assert tuple(map(sum, zip(*groups.values()))) == (76,30339456)
    return {"source_status_sha256":STATUS_SHA, "training_witness_sha256":WITNESS, "fixed_tape":TAPE,
            "native_frozen_teacher_sha256":TEACHER,"population":sources,"one_based_batches":steps,
            "unique_tensor_count_and_coordinates":groups,"unique_student_tensors":76,"unique_parameters":30339456,
            "matched_state_batch_cells":24,"owned_positions_over_panel":6*sum(s["owned_targets"] for s in steps),
            "ordered_edges_over_panel":6*sum(s["pair_occurrences"] for s in steps),"development_access":0}


if __name__ == "__main__":
    generated = json.dumps(census(),indent=2) + "\n"
    assert generated.encode("utf8") == Path(__file__).with_name("identities.json").read_bytes()
    print(generated,end="")
