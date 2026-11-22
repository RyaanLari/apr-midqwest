"""Rebuild the four-row training tape and prospective teacher donor cycle. No model imports."""
import argparse
from collections import Counter,defaultdict
from hashlib import sha256
from io import BytesIO
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import unicodedata
from zipfile import ZipFile

os.environ["TOKENIZERS_PARALLELISM"]="false"
os.environ["OPENBLAS_NUM_THREADS"]="1"
import psutil
from tokenizers import Tokenizer

ROOT=Path(__file__).resolve().parents[3]
FOUR=((0,1),(1,2),(0,1),(2,3))
WIT="e4ec6c1:workstreams/tensor_networks/language_warm_suffix/full-suffix.json"
ARCH="0438226:handoff/language-minilm-v1/peer/w2-warm-r1-suffix/native-analysis.zip"
BANK_CODE="W2-WARM-PERM-R1-v1"


def raw(spec):return subprocess.check_output(["git","show",spec],cwd=ROOT)


def sha(data):return sha256(data).hexdigest()


def digest(item):return sha(json.dumps(item,sort_keys=True,separators=(",",":"),ensure_ascii=False).encode())


def read_expected(path,expected):
    b=path.read_bytes()
    if sha(b)!=expected:raise ValueError("Unexpected source payload: "+str(path))
    return b


def parse_rows(canonical):
    base=canonical/"artifacts"; corpus=read_expected(base/"proto001-wikitext-articles-v2/wikitext2.train.jsonl","07d1fa60efdf41997270e43dc84a0e68a9defadf473dc6de8987cab728a20e91")
    vocab=read_expected(base/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json","8414cab924d8b9b33013f0d221c5862f365ee9be39c5c2bfae8a5a9e970478a6")
    tok=Tokenizer.from_str(vocab.decode())
    articles={}
    for r in map(json.loads,corpus.splitlines()):
        assert r["split"]=="train" and r["document_id"] not in articles
        articles[r["document_id"]]=r["text"]
    order=sorted(articles)
    assert len(order)==256
    random.Random(int(digest(["BASE-002-D1",209837,"batch-order",0])[:16],16)).shuffle(order)
    windows=[];docs={}
    for doc in order:
        text=unicodedata.normalize("NFC",articles[doc].replace("\r\n","\n").replace("\r","\n"))
        ids=tok.encode(text,add_special_tokens=False).ids;docs[doc]=ids
        for first in [1]+list(range(128,len(ids),64)):
            if first>=len(ids):continue
            end=min(len(ids),128 if first==1 else first+64)
            start=max(0,end-128)
            windows.append(dict(document_id=doc,epoch=0,start=start,end=end,first_owned=first,input_token_ids_sha256=digest(ids[start:end])))
            if len(windows)==1016:
                return [windows[k:k+4] for k in range(0,1016,4)],docs
    raise ValueError("Insufficient fitting schedule")


def semantic(w,ids):
    length=w["end"]-w["start"];lo=w["first_owned"]-1;hi=w["end"]-2
    valid=list(range(lo,hi+1))
    stride=[w["start"]+p for p in (1,length//3,(2*length)//3,length-2)]
    if len(valid)<4:loc=valid
    elif len(set(stride))==4 and min(stride)>=lo:loc=stride
    else:loc=[valid[j*(len(valid)-1)//3] for j in range(4)]
    assert all(w["first_owned"]<=k+1<w["end"] for k in loc)
    sample=f"0/{w['document_id']}/{w['start']}-{w['end']}"
    keys=[dict(sample_id=sample,document_id=w["document_id"],offset=k,token_id=ids[k]) for k in loc]
    pairs=[list(e) for e in FOUR if max(e)<len(loc)]
    triples=[list(e) for e in ((0,1,2),(1,2,3)) if max(e)<len(loc)]
    return {"keys":keys,"pairs":pairs,"triples":triples}


def assignment(rows):
    buckets=defaultdict(list)
    donor={r["step"]:None for r in rows}
    for r in rows:
        if r["pairs"]:buckets[tuple(map(tuple,r["pairs"]))].append(r)
    for layout,group in buckets.items():
        if len(group)<2:raise ValueError("Nonempty singleton graph group")
        def key(row):
            text="\n".join(map(str,(BANK_CODE,row["step"],row["batch_sha256"],row["relation_sha256"])))
            return sha256(text.encode()).digest(),row["step"]
        order=sorted(group,key=key)
        for source,other in zip(order,order[1:]+order[:1]):
            assert source["step"]!=other["step"] and source["identity"]!=other["identity"]
            donor[source["step"]]=other["step"]
    return donor


def extract(canonical):
    witness_bytes=raw(WIT);assert sha(witness_bytes)=="19bc3634447b228ada8a3068d0274d42aa00b6aa7a959e4439082f542dc33458"
    witness=json.loads(witness_bytes);tape,docs=parse_rows(canonical)
    assert digest(tape)=="686e742c076dc2e83a90c3bf9f7d757372d88f03c0fd40a6dcbc51995e12b23f"
    assert digest(tape[127:])==witness["suffix_sha256"]=="cd667c739ca09a9766e33b3a926a05ac6d65dd4a4fe11607f07fc43198042a4b"
    assert digest(tape[:127])==witness["prefix_sha256"]=="c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
    zfile=raw(ARCH);z=ZipFile(BytesIO(zfile))
    rp="W2-WARM-R1-SUFFIX/"
    identity=json.loads(z.read(rp+"identity.json"))
    def restore(a):return json.loads(z.read(rp+a+"/restore.json"))
    old=restore("warm_ordinary_kd");assert old==restore("warm_sparse_r1_lambda4")
    assert old["source_checkpoint_sha256"]=="d32242b6fdb7e401cf47a2235ffae0f644324adb2c1630c7bfdb2fc15035c614"
    assert old["student_tensor_sha256"]=="d96ffdae1e4da1803ec30c8a179c94cc31029419b05793408224056426b21e20"
    assert old["source_step"]==127 and old["source_owned_targets"]==32976
    journal=[json.loads(l) for l in z.read(rp+"warm_sparse_r1_lambda4/fit-attempts.jsonl").splitlines()]
    assert len(journal)==127
    rows=[];all_owners=set()
    for batch,w,arch in zip(tape[127:],witness["rows"],journal,strict=True):
        step=w["step"]
        for x in batch:
            own={(x["document_id"],i) for i in range(x["first_owned"],x["end"])}
            assert not (own&all_owners)
            all_owners.update(own)
        b0=batch[0];sem=semantic(b0,docs[b0["document_id"]]);sg=digest(sem)
        assert w["batch_sha256"]==arch["batch_sha256"]==digest(batch) and sg==w["relation_sha256"]
        assert [{**x,"owned":x["end"]-x["first_owned"]} for x in batch]==w["four_B1_rows"]
        raw_terms=arch["values"]["relation"];assert {k:raw_terms[k] for k in sem}==sem
        assert set(raw_terms)=={"keys","pairs","triples","raw_losses"} and set(raw_terms["raw_losses"])==({"relation"} if sem["pairs"] else set())
        assert arch["logical_step"]==step and arch["values"]["optimizer_applied"] and arch["owned_targets"]==w["owned_targets"]
        loc=[k["offset"] for k in sem["keys"]]
        rows.append(dict(step=step,batch_sha256=digest(batch),relation_sha256=sg,pairs=sem["pairs"],
                         document=b0["document_id"],identity=sem["keys"][0]["sample_id"],
                         endpoint_offsets=loc,relative_positions=[v-b0["start"] for v in loc],B1=[b0["start"],b0["end"]],
                         first_window_input_sha256=b0["input_token_ids_sha256"]))
    src=assignment(rows);by={r["step"]:r for r in rows}
    live=[r for r in rows if r["pairs"]]
    assert len(all_owners)==32779 and set(r["step"] for r in live)==set(j for j in src.values() if j is not None)
    assert [r["step"] for r in rows if not r["pairs"]]==[164] and len(live)==126
    assert min(len({r["identity"] for r in live}),len({r["first_window_input_sha256"] for r in live}))==126
    assert len(set(map(lambda r:tuple(map(tuple,r["pairs"])),live)))==1
    articles=Counter(r["document"] for r in live)
    cross=0;fwd=0;overlap=0;shared_context=0;diff_offsets=0;same_context_len=0;flat=[]
    for r in rows:
        donor=src[r["step"]]
        if donor is not None:
            t=by[donor];same_doc=r["document"]==t["document"];cross+=not same_doc
            fwd+=donor>r["step"]
            overlap+=same_doc and bool(set(r["endpoint_offsets"])&set(t["endpoint_offsets"]))
            shared_context+=same_doc and max(r["B1"][0],t["B1"][0])<min(r["B1"][1],t["B1"][1])
            diff_offsets+=r["relative_positions"]!=t["relative_positions"]
            same_context_len+=r["B1"][1]-r["B1"][0]==t["B1"][1]-t["B1"][0]
        flat.append([r["step"],donor])
    assert cross==111 and fwd==68 and not overlap
    cur=min(src);visited=set()
    while cur not in visited:
        visited.add(cur);cur=src[cur]
    assert cur==min(src) and len(visited)==126
    small=dict(teacher_device=identity["device"],teacher_sha256=identity["teacher_tensor_sha256"],
               shared_restore={k:old[k] for k in ("source_checkpoint_sha256","student_tensor_sha256","amp_sha256","cpu_rng_sha256","cuda_rng_sha256","restore_sha256")},
               original_optimizer_identical=True,model_free_reconstruction=True,original_intact_archive_sha256=sha(zfile))
    summary=dict(steps=127,owned_targets=len(all_owners),edges=504,unique_edges_per_nonempty=3,empty=[164],
                 nonempty=126,all_in_one_cycle=True,cross_article=cross,same_article=126-cross,eligible_article_counts=dict(articles),
                 next_in_time=fwd,earlier_donors=126-fwd,shared_predictor_offsets_and_document=overlap,
                 physically_overlapping_context_same_article=shared_context,
                 same_context_length=same_context_len,different_relative_predictor_positions=diff_offsets,
                 first_b1_tokens=sum(r["B1"][1]-r["B1"][0] for r in live),fp32_occurrence_bytes=126*4*4,
                 teacher_bank_file_in_intact_fit_journal=False,recipient_donor_json_sha256=digest(flat),metadata=small)
    return flat,summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--canonical",type=Path,required=True);args=parser.parse_args()
    psutil.Process().cpu_affinity([1])
    m,result=extract(args.canonical)
    print(json.dumps(dict(results=result,ordered_step_and_donor=m),indent=2,sort_keys=True))
