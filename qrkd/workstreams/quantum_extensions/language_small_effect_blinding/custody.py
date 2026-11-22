"""Private filesystem boundary. Only the one digest of all inspected bytes is releasable."""
import hashlib
import json
import os
from pathlib import Path
import tempfile
from blind import canonical, decode, require, sha


class Escrow:
    def __init__(self,root):
        self.root=Path(root).resolve(strict=True)
        self.entries={}
    def path(self,name):
        p=(self.root/name).resolve(strict=True)
        require(p.is_file() and p.is_relative_to(self.root))
        return p
    def record(self,name,h,size):
        row=[h,size]
        require(self.entries.setdefault(name,row)==row)
    def read(self,name,expected=None):
        b=self.path(name).read_bytes()
        h=sha(b)
        require(expected is None or h==expected)
        self.record(name,h,len(b))
        return b
    def json(self,name,expected=None):
        return decode(self.read(name,expected))
    def stream(self,name,expected,size):
        p=self.path(name)
        require(size>0 and p.stat().st_size==size)
        digest=hashlib.sha256()
        with p.open("rb") as f:
            for block in iter(lambda:f.read(2**21),b""):
                digest.update(block)
        h=digest.hexdigest()
        require(h==expected and p.stat().st_size==size)
        self.record(name,h,size)
    def seal(self):
        require(bool(self.entries))
        return sha(canonical({"domain":"W2-SMALL-R1-P8-native-escrow-v1","entries":self.entries}))


def write_once(path,obj):
    """Publish a complete JSON atomically. A repeat may reproduce the identical release."""
    path=Path(path)
    payload=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+"\n").encode("utf-8")
    # The tmp carries only the allowlisted public result, never raw escrow data.
    with tempfile.NamedTemporaryFile(dir=path.parent,prefix=".masked-",delete=False) as tmp:
        tmp.write(payload)
        tmp.flush()
        os.fsync(tmp.fileno())
        scratch=Path(tmp.name)
    try:
        try:
            os.link(scratch,path)
        except FileExistsError:
            require(path.read_bytes()==payload)
    finally:
        scratch.unlink()
