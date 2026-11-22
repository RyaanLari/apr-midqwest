"""Crosscheck the repaired IMDb source consumer and one genuine development checkpoint."""
from collections import Counter
from hashlib import sha256
import gzip,json,os,subprocess,sys,types,unicodedata
from pathlib import Path
for k in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS"):os.environ[k]="1"
os.environ.update(HF_HUB_OFFLINE="1",USE_TF="0",USE_FLAX="0",TOKENIZERS_PARALLELISM="false")
import torch
from tokenizers import Tokenizer
from transformers import GPT2Config,GPT2LMHeadModel

def read(p):return json.loads(p.read_bytes())
def denied(fn):
    try:fn()
    except ValueError:return True
    raise AssertionError("Invalid source accepted")
def main(can,checkpoint):
    art=can/"artifacts";d=art/"proto001-imdb-movie-groups-v2/ledger";old=art/"proto001-group-ledger-v1/language"
    raw=art/"base002-language-scoring-imdb-g2-20261122"
    current="523d607c6a28b2a00dd741abee1b4b6400cacb1a0091f33b15a1800896851f0f"
    legacy="2989d5a20ea5447b40a881bff47fc83bd6f8360107f21b14b15953256a23cff5"
    sys.path.insert(0,str(can/"src"));shim=types.ModuleType("verified_g2_shim");sys.modules[shim.__name__]=shim
    code=subprocess.check_output(["git","show","865367b34fb654209a164c7ddaea50df97e91899:workstreams/classical_baselines/language_scoring/release.py"])
    exec(compile(code,"accepted candidate release.py","exec"),shim.__dict__)
    r=shim.load_release(d,"imdb",current)
    assert denied(lambda:shim.load_release(old,"imdb",legacy))
    assert denied(lambda:shim.load_release(d,"imdb",legacy))
    assert denied(lambda:shim.load_sources(r,old,"dev"))
    assert denied(lambda:shim.load_sources(r,d,"rep"))
    meta=read(d/"imdb.selected.json");full={}
    with gzip.open(d/"imdb.rows.jsonl.gz","rt",encoding="utf8") as f:
        for row in map(json.loads,f):
            if row["id"].startswith("imdb:published-train:"):full[row["id"]]=row
    collect={};pairs={}
    for lane in ("train","dev"):
        s=shim.load_sources(r,d,lane);assert list(s)==meta[lane]
        counts=Counter();exact=Counter()
        for ident,doc in s.items():
            ledger=full[ident];text=unicodedata.normalize("NFC",doc.text)
            norm=" ".join(text.casefold().split())
            assert sha256(norm.encode()).hexdigest()==ledger["content"] and ledger["lane"]==lane and ledger["component"]==doc.source_group
            counts[doc.source_group]+=1;exact[sha256(text.encode()).hexdigest()]+=1
        collect[lane]={"physical_rows":len(s),"components":len(counts),"largest_component_multiplicity":max(counts.values()),"exact_input_texts":len(exact)}
        pairs[lane]=set(counts)
    assert pairs["train"].isdisjoint(pairs["dev"])
    req=read(raw/"smoke-request.json"); rows=req["documents"][0]["documents"];assert len(rows)==1
    ident=rows[0]["document_id"]; source=shim.load_sources(r,d,"dev")[ident]
    assert ident=="imdb:published-train:row10760" and source.source_group==req["documents"][0]["source_group"]
    tokenizer=Tokenizer.from_file(str(art/"spec002-gpt2-checkpoint-20261122T050508Z/model/tokenizer.json"))
    tokens=tokenizer.encode(source.text,add_special_tokens=False).ids[:128]
    assert len(tokens)==128 and rows[0]["windows"]==[[0,128,1]]
    assert sha256(checkpoint.read_bytes()).hexdigest()=="a49c88b0d6b06d426395b3c1f4d0a7663a4dc76d68a8f9d59cd2af3ffd3bac43"
    torch.set_num_threads(1);torch.set_num_interop_threads(1);cp=torch.load(checkpoint,weights_only=True,map_location="cpu",mmap=True)
    cfg=GPT2Config.from_dict(cp["identity"]["architecture"]);cfg._attn_implementation="eager"
    model=GPT2LMHeadModel(cfg).eval();model.load_state_dict(cp["student"])
    row=torch.tensor([tokens]);gold=row[0,1:]
    with torch.inference_mode():logits=model(row[:,:-1],use_cache=False).logits[0].double()
    ce=torch.nn.functional.cross_entropy(logits,gold,reduction="none");neg=float(torch.nn.functional.cross_entropy(logits,gold.roll(1)))
    rec=read(raw/"archived-kd-development-smoke.json");delta=abs(float(ce.mean())-rec["batched"]["mean_nll"])
    assert len(ce)==127 and delta<2e-5
    # Extreme class substitution gives a direction guaranteed by the loss algebra.
    adversarial=float(torch.nn.functional.cross_entropy(logits,logits.argmin(dim=-1)))
    assert adversarial > float(ce.mean()) and not torch.equal(gold,logits.argmin(dim=-1))
    return {"g2":collect,"gd_example":ident,"movie":full[ident]["provenance"],"rejected_stale_or_unauthorized_source_cases":4,"native_eager_127_nll":float(ce.mean()),"mean_difference":delta,"permuted_label_nll":neg,"historical_roll_difference_above_point_one":abs(neg-float(ce.mean()))>.1,"lowest_logit_label_nll":adversarial,"official_rows":0}
if __name__=="__main__":print(json.dumps(main(Path(sys.argv[1]),Path(sys.argv[2])),indent=2))
