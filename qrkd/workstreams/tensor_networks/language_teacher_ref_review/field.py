"""Rebuild all real public causal masks, input IDs and the paired numerators from a returned native bundle."""
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import struct
import unicodedata
os.environ["RAYON_NUM_THREADS"]="1"
os.environ["TOKENIZERS_PARALLELISM"]="false"
from tokenizers import Tokenizer

from check_owners import FULL, TOKEN, SEALED, serial
from pair_totals import comparisons, verify_total, check

HERE=Path(__file__).resolve().parent


def sha(data):
    return sha256(data).hexdigest()


def packed(bools):
    raw=bytearray((len(bools)+7)//8)
    for i,set_ in enumerate(bools):
        if set_:raw[i//8] |= 1<<(i%8)
    return bytes(raw).hex()


def actual_field(read, artifacts):
    """read(name) returns untouched bytes of a local ZIP or immutable Git-backed name."""
    owners=json.loads((HERE/"owners.json").read_bytes())
    sealed=json.loads(SEALED.read_bytes())
    original=(artifacts/FULL).read_bytes(); tokenizer=(artifacts/TOKEN).read_bytes()
    check(sha(original)==owners["public_full_dev_sha256"] and sha(tokenizer)==owners["tokenizer_sha256"], "Public sources")
    pub={r["document_id"]:r for r in (json.loads(s) for s in original.splitlines())}
    tok=Tokenizer.from_str(tokenizer.decode("utf8"))
    raw=read("result.json"); endpoint=json.loads(raw)
    check(endpoint["scorer_sha256"]=="642e3f50c0e588337ef21aefbf2cfa020041da0c78dbd68cc33022cb3a65392e", "Unapproved collector")
    check(endpoint["teacher_fp16_tensor_sha256"]=="50a4abf42ec3d650b223e4f3c9777e2a34d48b2d415ec46d2b1beb2b32ddbdc8"
          and endpoint["teacher_sha256"]=="248dfc3911869ec493c76e65bf2fcf7f615828b0254c12b473182f0f81d3a707", "Wrong teacher")
    check(endpoint["source_native_commit"]=="de70cf1dd6c0f57ef59455a8eefe5c493c5d722e" and endpoint["type"]=="original_frozen_teacher", "Wrong native method")
    check(endpoint["teacher_eval_mode"] and not endpoint["autocast"] and not endpoint["matmul_tf32"] and not endpoint["cudnn_tf32"]
          and endpoint["attention"]=="sdpa" and endpoint["actor_dtype"]=="torch.float16" and endpoint["precision"]=="float64"
          and endpoint["student_calls"]==endpoint["optimizer_updates"]==endpoint["missing"]==endpoint["duplicates"]==0, "Actor/score convention")
    check((endpoint["temperature"],endpoint["context"],endpoint["stride"],endpoint["evaluation_microbatch_rows"],endpoint["evaluation_logit_tile_tokens"])==(1.,128,64,4,128),"Scoring convention")
    sel=read("selection.json"); wt=read("witnesses.json")
    check(sha(sel)==endpoint["selection_sha256"] and sha(wt)==endpoint["witnesses_sha256"],"Selection/witness hashes")
    selection=json.loads(sel);witnesses=json.loads(wt)
    check(selection["panel_article_ids_sha256"]==endpoint["panel_article_ids_sha256"]==owners["sorted_ids_sha256"] and
          selection["panel_owner_sha256"]==endpoint["panel_owner_sha256"]==witnesses["panel_owner_sha256"]==owners["owners_28_sha256"],"Original owner panel")
    chart=[];all_layouts=[];mbs=windows=calls=0;article_shas=[]
    for i,(spec,article,registered) in enumerate(zip(owners["articles"],endpoint["articles"],selection["articles"],strict=True)):
        name=spec["id"]; n=spec["owned"]+1
        txt=unicodedata.normalize("NFC",pub[name]["text"].replace("\r\n","\n").replace("\r","\n"))
        ids=tok.encode(txt,add_special_tokens=False).ids
        check(len(ids)==n and sha(serial(ids))==sealed["cases"][i]["token_ids_sha256"],"Article tokens changed")
        buf=read(f"article-{i:02d}.json");article_shas.append(sha(buf))
        check(sha(buf)==article["sha256"],"Article byte digest")
        r=json.loads(buf);native=r["per_article"]
        check(name==article["article_id"]==registered["document_id"]==r["article_id"] and r["article_index"]==i==registered["article_index"]
              and n-1==native["valid_tokens"]==article["owned"]==registered["owned_targets"] and native["owned_key_sha256"]==registered["article_owner_sha256"],"Paired score owner")
        check(r["hidden_dtype"]==r["head_input_dtype"]==r["head_output_dtype"]=="torch.float16" and r["duplicate_owners"]==r["missing_owners"]==0,"Observed acquisition precision/coverage")
        spans=[];seen=1
        while seen<n:
            end=min(n,128 if seen==1 else seen+64);start=max(0,end-128)
            spans.append([start,end,seen]);seen=end
        check(sha(serial(spans))==spec["window_layout_sha256"],"Independent layout mismatch")
        all_layouts.append([name,spans]);windows+=len(spans);n_head=0
        for pos,mb in zip(range(0,len(spans),4),r["masks"],strict=True):
            cells=spans[pos:pos+4]
            check(mb["window_spans"]==[[lo,first,hi] for lo,hi,first in cells],"Native original context spans")
            width=max(hi-lo for lo,hi,first in cells)
            att=[];ow=[];flat=[]
            for lo,hi,first in cells:
                att.extend(lo+t<hi for t in range(width))
                ow.extend(first<=lo+t+1<hi for t in range(width-1))
                flat.extend(ids[lo:hi]+[50256]*(width-(hi-lo)))
            am,om=mb["attention_mask"],mb["shifted_target_owner_mask"]
            check(am["shape"]==[len(cells),width] and om["shape"]==[len(cells),width-1] and
                  am["packed_little_bit_order_hex"]==packed(att) and om["packed_little_bit_order_hex"]==packed(ow),"Mask, causal shift or padding mismatch")
            check(sha(struct.pack("<"+"q"*len(flat),*flat))==mb["input_ids_sha256_le_i8"] and sum(ow)==mb["owned_targets"],"Input IDs or token count")
            n_head+=(sum(ow)+127)//128;mbs+=1
        check(r["native_head_calls"]==n_head,"Unexpected number of actual lm_head tiles")
        calls+=n_head
        check(native["nll_precision"]=="float64" and native["total_nll"]==article["sum"] and
              math.isclose(native["total_nll"],native["documents"][0]["nll_sum"],rel_tol=1e-13,abs_tol=1e-9),"Per-article native numerator")
        chart.append({"id":name,"owned":n-1,"nll_sum":article["sum"],"owned_key_sha256":native["owned_key_sha256"]})
    check(windows==1830==endpoint["native_window_count"] and sha(serial(all_layouts))==endpoint["window_owner_plan_sha256"],"Returned full window plan")
    for expected,actual in zip(owners["witnesses"],witnesses["witnesses"],strict=True):
        for a,b in (("document_id","document_id"),("target_index","target_offset"),("target_id","target_token_id"),
                    ("local_predictor","predictor_local_index"),("window_start","window_start"),("window_end_exclusive","window_end"),("first_owned","first_owned_target")):
            check(expected[a]==actual[b],"Witness causal identity")
        check(actual["same_scored_forward"] and actual["vocab_size"]==50257 and actual["dtype"]=="<f2" and actual["raw_bytes"]==100514,"Witness precision/vocabulary")
    def reduced(r):
        return {"owned":r["owned_targets"],"nll_sum":r["nll_sum_fp64"],"mean_nll":r["mean_nll"],"ppl":r["perplexity"]}
    paired=comparisons(chart,reduced(endpoint))
    verify_total(reduced(endpoint["sensitivity_26"]),paired["sensitivity_26"]["teacher"])
    check(endpoint["sensitivity_26"]["panel_owner_sha256"]==owners["owners_26_sha256"],"Fixed26 owner SHA")
    return {"scope":"actual public teacher-only 28/26, authentic aggregate, complete masks and existing student sidecars",
            "result_sha256":sha(raw),"selection_sha256":sha(sel),"witness_sha256":sha(wt),"article_file_sha256":article_shas,
            "verified_windows":windows,"verified_microbatches":mbs,"verified_head_tiles":calls,
            "teacher_archive_sha256":endpoint["teacher_sha256"],"teacher_tensor_sha256":endpoint["teacher_fp16_tensor_sha256"],
            "device":endpoint["device"],"actor_dtype":endpoint["actor_dtype"],"score_reductions_dtype":endpoint["precision"],
            "per_article":chart,"paired":paired,"original_printed_S01_T3_teacher_ppl":1.5362}
