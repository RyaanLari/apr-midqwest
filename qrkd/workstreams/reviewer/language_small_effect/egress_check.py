"""Replay the real peer publication gate on synthetic candidates using immutable source."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile

REMOTE = "ecac48eee3f27d1f17ae80a314bf902c4cdb308a"
AUDIT = "handoff/language-small-effect-v1/peer/audit/"
CORE = "9703dbfe1cd110441d2585f0d41e611c2a641da6"


def main():
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        sources = {name:(REMOTE,AUDIT+name) for name in ("publication_gate.py", "test_publication_gate.py")}
        sources["blind.py"] = (CORE,"workstreams/quantum_extensions/language_small_effect_blinding/blind.py")
        hashes = {}
        for name,(ref,path) in sources.items():
            data = subprocess.check_output(["git","show",ref+":"+path])
            hashes[name] = hashlib.sha256(data).hexdigest()
            (root/name).write_bytes(data)
        measured = json.loads(subprocess.check_output([sys.executable,"-s","-B",str(root/"test_publication_gate.py"),
                                                       str(root/"blind.py")],cwd=root))
        assert measured == {"all_rejections_generic":True,"central_public_fields":22,
                            "negative_controls":41,"positive_controls":2}
        return dict(source=hashes, **measured)


if __name__=="__main__":
    print(json.dumps(main(),indent=2))
