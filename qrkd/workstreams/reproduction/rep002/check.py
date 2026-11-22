"""Non-scientific negative and known-answer fixtures for the L1 panel and development adapter."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile

from analysis import compare
from recipe import P, ROOT, emit, encoded, immutable, jobs, sha
from dispatch import archive_tail
from development import score_docs
from workstreams.reproduction.rep002.prepare import census
from qrkd.language_training import TrainConfig
import torch
from transformers import GPT2Config, GPT2LMHeadModel


class Tokenizer:
    def encode(self, text, add_special_tokens=False):
        assert not add_special_tokens
        class Encoded:
            ids = [int(x) for x in text.split()]
        return Encoded()


def must_fail(fn):
    try:
        fn()
    except ValueError:
        return
    raise AssertionError("Adversarial input was accepted")


def main(out):
    cfgs = list(jobs())
    for _, _, cfg in cfgs:
        TrainConfig(**cfg)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        work = Path(tmp)
        assert emit(work)==emit(work)
        negative = work/"negative.json"
        immutable(negative, 1)
        must_fail(lambda: immutable(negative, 2))
        from journal import verify
        end={"epoch":3,"document":0,"window":0}
        keys=[[0,"s",0,4,1]]
        event={"step":1,"from":{"epoch":0,"document":0,"window":0},"next":end,"windows":keys,
               "valid_targets":3,"ce_sum":1.3,"kd_sum":0.,"optimizer_applied":True}
        example=work/"event.jsonl"
        example.write_bytes(encoded(event))
        expected={"owned":3,"windows":1,"steps":1,"order_sha256":hashlib.sha256(encoded(keys[0])).hexdigest()}
        assert verify(example,expected,end)["applied_steps"]==1
        must_fail(lambda: verify(example,dict(expected,order_sha256="changed"),end))
        journal = work/"steps"
        journal.write_bytes(b"saveduncommitted")
        archive_tail(journal, 5, work)
        assert (work/"uncommitted-journal.bin").read_bytes()==b"uncommitted"
        must_fail(lambda: archive_tail(journal, 99, work))
        rows = [{"corpus": cfg["corpus"], "seed":cfg["seed"], "arm":arm, "owned_targets":100,
                 "owned_key_sha256":"synthetic", "nll_sum": 100. if arm in P["analysis"]["primary_references"] else 102.}
                for _,arm,cfg in cfgs]
        assert all(r["decision"]=="unresolved" for r in compare(rows))
        must_fail(lambda: compare(rows[:-1]))
        rows[0]["owned_targets"]=99
        must_fail(lambda: compare(rows))
        records = [{"document_id":d,"source_group":"fixture-"+d,"split":"validation","text":txt}
                   for d,txt in (("z","1 2 3 4"),("a","1 2 3 4"),("b","2 1"),("nop","4"),("blank"," "))]
        ds=work/"dev.jsonl"
        ds.write_bytes(b"".join(encoded(x) for x in records))
        tokenizer = Tokenizer()
        aliases = census(ds,"validation",tokenizer)
        torch.set_num_threads(1)
        torch.manual_seed(346)
        model = GPT2LMHeadModel(GPT2Config(vocab_size=8,n_positions=16,n_embd=16,n_layer=1,n_head=2)).double().eval()
        with torch.inference_mode():
            result = score_docs(model,ds,aliases,tokenizer,0)
            nlls=[]
            for row in records:
                ids=tokenizer.encode(row["text"]).ids
                if len(ids)>1:
                    x=torch.tensor([ids])
                    logits=model(x).logits[0,:-1].double()
                    nlls.append(float(torch.nn.functional.cross_entropy(logits,x[0,1:],reduction="sum")))
        assert result["metrics"]["unique"]["owned_targets"]==4
        assert result["metrics"]["physical"]["owned_targets"]==7
        error=abs(sum(nlls)-result["metrics"]["physical"]["nll_sum"])
        assert error<1e-10, error
        immutable(out,{"configs":len(cfgs),"panel_contrasts":18,"boundary":"unresolved",
                       "owned_unique":4,"owned_physical":7,"native_vs_adapter_nll_error":error,
                       "queue_sha256":sha(work/"queue.json"),"fixtures":"CPU synthetic; no official rows"})


if __name__=="__main__":
    main(Path(sys.argv[1]))
