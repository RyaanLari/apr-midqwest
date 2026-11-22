"""Frozen one-factor 32-update protocol and numerical custody."""

import hashlib
import json
from pathlib import Path

ID = "W2-EARLY32"
KD, L2 = "ordinary_kd", "row_l2_sparse_r1"
DOSE, TOKENS, EDGES, DEV = 32,8365,128,118080
PAIRS = 6
MAX_PHYSICAL_PER_ARM, MAX_SKIPS = 35,4
WALL, DRAIN = 600,30
TAPE = "49de950a17afd4aa249902b4f2f1d97ac49faf5acd91a71837dca148debb710f"
FULL_TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
WITNESS = "f969ef22ef43726a54beb9f1ca30d6109f2a08bd16866c53e49bd63039e7fe7c"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
INPUT = "cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
OWNER = "01a20287-35e1-74b0-afc2-4147f67919b6"
DEVICE = "e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
NODE = "5770026f4318a6c4f0fdcce691fff65a89f1a40b60a89e996c824c5507f2be00"
LIMITS = {"max_utility_wall_s":WALL,"reserve_drain_s":DRAIN,
          "max_utility_updates":2*PAIRS*MAX_PHYSICAL_PER_ARM,"max_evaluation_targets":2*PAIRS*DEV}
UPSTREAM = {"contract.py":"96f5ad40cd1740deb31ea66de951022c4ced24ebad568291f8665c756b29382a",
            "fit.py":"06f811212609285493eca4a1b5c54edd24662ba4b4debfb96d2a350f565d384f",
            "run_pilot.py":"782ef55b079e773400dc44ddbe5d6ccb30907a54d7b323ce5936f7486cf018bc",
            "run_confirmation.py":"5e0450a24f95edca3a7e3c5a15537d6e55e8afaa69041234df776f17d9dcdc56"}


def need(ok,message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def digest(value):
    raw=json.dumps(value,sort_keys=True,separators=(",",":"),ensure_ascii=False,allow_nan=False).encode("utf8")
    return hashlib.sha256(raw).hexdigest()


def capacity(applied,attempts,skips):
    need(0<=applied<=DOSE and attempts==applied+skips and 0<=skips<=MAX_SKIPS,
         "The native paired scientific and physical cursors differ.")
    if applied==DOSE:
        need(skips<MAX_SKIPS and attempts<=MAX_PHYSICAL_PER_ARM,"The terminal dose exceeded the skip cap.")
        return False
    need(skips<MAX_SKIPS and attempts<MAX_PHYSICAL_PER_ARM,"The next early update would exceed the physical limit.")
    return True


def assert_roster(rows,old):
    need(len(rows)==PAIRS and [r["index"] for r in rows]==list(range(1,PAIRS+1))
         and all(r["stage"]=="exploratory" for r in rows),"Wrong fresh exploratory roster.")
    need(all(type(r[k]) is int and 0<=r[k]<2**64 for r in rows for k in (
             "master_seed","initialization_seed","dropout_seed"))
         and all(len({r[k] for r in rows})==PAIRS for k in ("master_seed","initialization_seed","dropout_seed")),
         "Fresh random streams were rounded or reused.")
    enrolled={r["master_seed"] for r in rows}
    frozen={r["master_seed"] for r in (*old["pilot"],*old["confirmation"])}|{209837,209849}
    need(not (enrolled & frozen) and all(r["arm_order"]==([KD,L2] if r["index"]%2 else [L2,KD]) for r in rows),
         "An enrolled seed or arm order differs from the prespecified paired schedule.")
    return rows


def assert_prefix(digest_native,bundle,witness):
    batches,tape=bundle[5:7]
    prefix=witness[:DOSE]
    need(len(witness)==len(tape)==len(batches)==127 and digest_native(tape)==FULL_TAPE
         and digest_native(tape[:DOSE])==TAPE and digest(prefix)==WITNESS
         and sum(r["owned_targets"] for r in prefix)==TOKENS
         and sum(r["pair_occurrences"] for r in prefix)==EDGES
         and all(r["step"]==i and r["pair_occurrences"]==4 and r["batch_sha256"]==digest_native(raw)
                 and r["owned_targets"]==sum(w.owned for w in batch)
                 for i,(r,raw,batch) in enumerate(zip(prefix,tape[:DOSE],batches[:DOSE],strict=True),1)),
         "Native tape, ordered relation support or registered 32-update prefix differs.")
    return prefix
