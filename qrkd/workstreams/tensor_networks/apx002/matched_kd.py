"""Read two pre-existing ordinary-KD P1 controls, checking the actual seed and layout."""
import argparse
import hashlib
import json
from pathlib import Path


def read(p):
    return json.loads(p.read_bytes())


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--base-raw",type=Path,required=True)
    p.add_argument("--raw",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    results=[]
    for seed in (104729,104759):
        path=args.base_raw/f"trial__development__ordinary_kd__s3__{seed}"
        r=read(path/"receipt.json")
        setup=read(path/"setup.json")
        tape=read(args.raw/f"vision.{seed}.tape.json")["hash"]
        assert r["trial"]["seed"]==seed and r["trial"]["temperature"]==2 and r["trial"]["beta"]==.5
        assert r["trial"]["relation_coefficient"]==0 and r["steps"]==128
        assert setup["paired_schedule"]["hash"]==tape
        assert r["teacher_sha256"]=="d762439a0201ffd41c07e1bbdcb02f950c33022f7131956a1bad8057edefe594"
        score=r["development"]
        result={"seed":seed,"base":score,"tape":tape,"setup_sha256":sha(path/"setup.json"),
                "receipt_sha256":sha(path/"receipt.json"),"checkpoint_sha256":sha(path/"student.latest.pt"),
                "teacher":r["teacher_sha256"],"role_raw_path":str(path),"effect_examples":{}}
        assert result["checkpoint_sha256"]==r["checkpoint_sha256"]
        for kernel in ("f2","p1"):
            for arm in ("dense","cap2","cap1"):
                apx=read(args.raw/f"vision.{seed}.{kernel}.{arm}.json")
                assert apx["init"]==setup["setup"]["initialization_sha256"]
                assert apx["tape_hash"]==tape and apx["dev"]["128"]["development_ids_sha256"]==score["development_ids_sha256"]
                result["effect_examples"][kernel+"."+arm]=apx["dev"]["128"]["correct"]-score["correct"]
        results.append(result)
    args.output.write_text(json.dumps(results,indent=1)+"\n",encoding="utf8")


if __name__=="__main__":
    main()
