"""Fixed eight-pair design and one-invocation source/ownership contracts."""

import hashlib
import importlib.util
import json
from pathlib import Path
import sys

EXECUTION = "W2-SMALL-R1-P8"
KD, L2 = "ordinary_kd", "row_l2_sparse_r1"
DOSE, TOKENS, DEV, EDGES = 127, 32976, 118080, 507
PAIRS, MAX_SKIP, MAX_ARM_ATTEMPTS = 8, 4, 131
WALL_S = 1200
TAPE = "c050439cd53a3bae95f7f6b4d0d25b946afee1f212af635b1d71670af3e72513"
OWNERS = "3d6e20237f619d837554b73a47c589bbfd5627d8751cae39e79402e22fbba59f"
PLAN = "54066c1d22e548ad20856fedac7554aaef9dd05c44f94c294c06b21fedecccc5"
BASE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
INPUT = "cddf1b8c07c77611c62b9abe99ccf1b07bbd22ef"
OWNER = "01a20287-35e1-74b0-afc2-4147f67919b6"
DEVICE = "e6a12728a75280db140f4ebd636c8fddaf67b5617f5119e37c384ffa14553c19"
NODE = "5770026f4318a6c4f0fdcce691fff65a89f1a40b60a89e996c824c5507f2be00"
PRIOR = {"identity_file_sha256": "c5ab701e049391fee4b1ba1f5a09d1d66541736209f774a96181fd287e9ddd3b",
         "approved_gate_sha256": "f7751cf0f4cdfa26243314efdfdac1a40697531330c53b965658a6f9ac7bf709"}
FROZEN = {
    "objective": "73990f8228c2e46895946956dd579f386c46deef6b40adf33a16fa1bfc4b179f",
    "route": "ecd27f7401eb8a12625bdcaadd5946fdfd518bfad40167fa56cac58717ea61eb",
    "amp_observer": "b7e64f59a7a7623b68ace33b457d33e85c7dde5b33a0f2d582a0d04631ac5753",
    "fit_witness": "837fd1a5731f8d75ce3f76d69ef91dc70a2e36a8719422e3392cfdd2abbbc791",
    "efficiency_runner": "5bd95e91a38e798fb39dbe5a1f3650358b4ba606e5e099e5fdb4f21ecb33f50b",
}
LIMITS = {"max_utility_wall_s": WALL_S, "max_utility_updates": PAIRS*2*MAX_ARM_ATTEMPTS,
          "max_evaluation_targets": PAIRS*2*DEV, "reserve_drain_s": 30}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(Path(path).read_bytes())


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def roster_pilot(roster):
    need(roster["native_study_id"] == "BASE-002-D1" and roster["fixed_data_seed"] == 209837,
         "Wrong native study or fixed tape donor.")
    rows = roster["pilot"]
    need(len(rows) == PAIRS and [row["index"] for row in rows] == list(range(1, PAIRS+1))
         and all(row["stage"] == "pilot" and set(row["arm_order"]) == {KD,L2}
                 and len(row["arm_order"]) == 2 for row in rows),
         "Wrong pilot seed count, stage, order, or arm identities.")
    fields = ("master_seed", "initialization_seed", "dropout_seed")
    need(all(len({row[key] for row in rows}) == PAIRS for key in fields)
         and all(isinstance(row[key], int) and row[key] >= 0 for row in rows for key in fields)
         and not ({209837, 209849} & {row["master_seed"] for row in rows})
         and not ({row["master_seed"] for row in rows} &
                  {row["master_seed"] for row in roster["confirmation"]})
         and all(rows[i]["arm_order"] == rows[i+1]["arm_order"][::-1] for i in range(0,PAIRS,2)),
         "Duplicate/excluded seed or non-counterbalanced adjacent pair block.")
    return rows


def capacity(applied, attempts, skips):
    need(0 <= applied <= DOSE and attempts == applied + skips and 0 <= skips <= MAX_SKIP,
         "Physical attempt and scientific cursor disagree.")
    if applied == DOSE:
        need(skips < MAX_SKIP, "Impossible completion after the absolute skip stop.")
        return False
    need(skips < MAX_SKIP and attempts < MAX_ARM_ATTEMPTS,
         "This arm reached the pre-attempt physical or verified-skip limit.")
    return True
