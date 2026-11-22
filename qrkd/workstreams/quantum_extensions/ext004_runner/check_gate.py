"""Verify the real outstanding gate, transporter, atomic single-use claim and synthetic USPS parser."""
import argparse
import bz2
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import authority
from core import (CANONICAL,HERE,ROOT,audited_selection,encoded,file_sha,gate,git,np,read,require,save,setup,
                  sha,tracked,validate_source_transport)


def check(output):
    main=git("rev-parse","refs/heads/main")
    frozen=audited_selection(main)
    wires={n:v["wire"] for n,v in frozen["signed_evidence"].items()}
    actual="src/qrkd/extension_screen.py"
    wire=validate_source_transport(tracked(main,actual),(ROOT/actual).read_bytes(),actual)
    negative={}
    def fail(name,fn):
        try: fn()
        except (ValueError,FileExistsError) as e: negative[name]=str(e)
        else: raise AssertionError("Guard failed: "+name)
    require(validate_source_transport(b"a\nb\n",b"a\r\nb\r\n","fixture")=="reversible_lf_to_crlf","Valid reversible EOL transport rejected")
    fail("changed_source",lambda:validate_source_transport(b"a\nb\n",b"a\r\nc\r\n","fixture"))
    fail("mixed_transport",lambda:validate_source_transport(b"a\nb\n",b"a\r\nb\n","fixture"))
    for tag in ("discovery","confirmation"):
        fail("live_"+tag,lambda:gate(tag))
        require("BASE-002" in negative["live_"+tag],"Unexpected live blocker")
    cli=subprocess.run([sys.executable,"-B","-X","utf8",str(HERE/"run.py"),"discovery","gate"],capture_output=True,text=True,cwd=ROOT)
    require(cli.returncode!=0 and "BASE-002 lacks a live, committed acceptance" in cli.stderr,"Production CLI did not fail closed")
    fail("producer_cannot_execute_USPS",lambda:authority.executor(main))
    require(authority.links_primary({"files":{"nested/primary.json":{"sha256":"aa"}}},"aa") and
            not authority.links_primary({"unrelated":{"sha256":"aa"}},"aa"),"Evidence locator mismatch")
    with TemporaryDirectory(dir=output.parent) as tmp:
        p=Path(tmp)
        marker=p/"one-use"
        authority.claim_once(marker,{"episode":"synthetic"})
        fail("second_claim",lambda:authority.claim_once(marker,{"episode":"another"}))
        require(read(marker)=={"episode":"synthetic"},"Initial claim changed")
        # Train-format synthetic pixel data. No downloaded USPS archive or real reserve labels.
        entries=[]
        pos=np.arange(28)*16//28
        archive=p/"synthetic.bz2"
        with bz2.open(archive,"wt",encoding="ascii") as f:
            for i in range(2048):
                x=np.zeros(256,dtype=np.uint8)
                for j in range(11): x[j]=255*((i>>j)&1)
                im=x.reshape(16,16)[pos[:,None],pos]
                entries.append({"rows":[i],"group":sha(im.tobytes())})
                f.write(str(i%10+1)+" "+" ".join(f"{j+1}:{1 if v else -1}" for j,v in enumerate(x))+"\n")
        ids,x,labels=authority.usps_rows(entries[::-1],archive)
        require(ids==list(range(2048))[::-1] and labels.tolist()==[i%10 for i in ids] and x.shape==(2048,1,28,28),
                "Synthetic USPS parser geometry or remapping failed")
    save(output,{"canonical_commit":main,"registered_inputs":frozen,"input_transports":wires,
                 "measured_extension_screen_text_transport":wire,"denied":negative,
                 "actual_production_gate_exit_code":cli.returncode,"synthetic_train_format_rows":2048,
                 "real_USPS_files_opened":0,"official_files_opened":0,"training_or_scoring_calls":0})


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    setup()
    check(args.out)
