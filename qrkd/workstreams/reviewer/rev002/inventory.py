"""Hash original measured artifacts only after all four registered result files exist."""
import hashlib
import json
from pathlib import Path
import sys

def main(raw):
    needed={"quality.json","inference.json","diagnostics.json","cost_and_weight_fd.json","summary.json","setup.json"}
    assert needed<={p.name for p in raw.iterdir() if p.is_file()}
    assert not any(p.name.endswith(".pending") or p.name.endswith(".partial") for p in raw.rglob("*"))
    inventory={}
    for path in sorted(raw.rglob("*")):
        if path.is_file() and path.name!="manifest.json":
            data=path.read_bytes()
            inventory[path.relative_to(raw).as_posix()]={"bytes":len(data),"sha256":hashlib.sha256(data).hexdigest()}
    obj={"task":"REV-002","run_id":raw.name,"files":inventory,"payload_count":len(inventory),"payload_bytes":sum(r["bytes"] for r in inventory.values())}
    path=raw/"manifest.json";payload=(json.dumps(obj,sort_keys=True,indent=2)+"\n").encode()
    if path.exists():assert path.read_bytes()==payload
    else:
        with path.open("xb") as f:f.write(payload)
    print(len(inventory),obj["payload_bytes"],hashlib.sha256(payload).hexdigest())
if __name__=="__main__":main(Path(sys.argv[1]))
