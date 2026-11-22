"""Check original exact replay and reconstruct shot counts from stored pair identities."""
import argparse
import hashlib
import json
from pathlib import Path


def get(path):
    return json.loads(path.read_bytes())


def digest(path):
    with path.open("rb") as s:
        return hashlib.file_digest(s,"sha256").hexdigest()


def count(pairs):
    unique=len({i for row in pairs for i in row})
    diagonal=any(i==j for i,j in pairs)
    return (3*unique*(10+diagonal),3*unique*(1+diagonal))


def verify(root,apx,domain):
    m=get(root/"manifest.json")
    if m["status"]!="complete":
        raise ValueError(f"Incomplete source domain {domain}.")
    seeds=set(r["seed"] for r in m["trials"])
    tapes={seed:get(root/f"schedule--primary--{seed}.json") for seed in seeds}
    original = []
    for row in m["trials"]:
        seed,lane,arm,q = [row[k] for k in ("seed","lane","arm","q")]
        if lane=="primary" and arm=="exact":
            name="vision" if domain=="mnist" else "language"
            old=apx/f"{name}.{seed}.p1.dense.json"
            observed=get(old)
            raw=observed["dev"][str(row["steps"])]
            match=all(row["development"][key]==raw[key] for key in row["development"])
            if not (match and row["end_model_sha256"]==observed["last_fingerprint"] and
                         row["tape"]==observed["tape_hash"]):
                raise ValueError(f"Original exact replay mismatch in {domain} seed {seed}.")
            original.append({"seed":seed,"original_sha256":digest(old),"state":row["end_model_sha256"]})
        if q is None:
            if any(row[key] for key in ("student_settings","teacher_settings","modeled_shots","gaussian_equivalent_shots")):
                raise ValueError(f"Unmeasured control charged shots: {domain}/{arm}")
            continue
        counts=[0,0]
        for k in range(row["steps"]):
            if domain=="mnist":
                batch=tapes[seed]["steps"][k//4 if lane=="cache" else k]
                pairs=[(4*i+h,4*j+h) for i,j in batch["tuples"]["quantum"] for h in range(4)]
            else:
                pairs=[(i,i+8) for i in range(8)]+[(i+8,i) for i in range(8)]
            s,t=count(pairs)
            if k%4 and arm in ("target_cache","both_stale"):
                t=0
                if arm=="both_stale":
                    s=0
            counts[0]+=s
            counts[1]+=t
        if counts != [row["student_settings"],row["teacher_settings"]]:
            raise ValueError(f"Settings differ from semantic tape: {domain}/{arm}")
        shots=q*sum(counts)
        tables=[row["modeled_shots"],row["gaussian_equivalent_shots"]]
        target=[0,shots] if arm.startswith("gaussian") else [shots,0]
        if tables!=target:
            raise ValueError(f"Shot or Gaussian accounting mismatch: {domain}/{arm}")
    return {"trials_verified":len(m["trials"]),"apx_bitwise_exact_replay":original,
            "modeled_shots":sum(r["modeled_shots"] for r in m["trials"]),
            "gaussian_equivalent_shots":sum(r["gaussian_equivalent_shots"] for r in m["trials"]),
            "physical_shots":sum(r["physical_shots"] for r in m["trials"])}


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("mnist","wikitext","apx","output"):
        cli.add_argument(f"--{k}",required=True,type=Path)
    w=cli.parse_args()
    result={domain:verify(getattr(w,domain),w.apx,domain) for domain in ("mnist","wikitext")}
    with w.output.open("x",encoding="utf8") as out:
        json.dump(result,out,indent=2,allow_nan=False)
        out.write("\n")


if __name__=="__main__":
    main()
