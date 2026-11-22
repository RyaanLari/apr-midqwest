"""Emit a direction-free receipt of the recovered KD journal's exact original 31 rows."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

from postmask import KD, LAST, PREFIX_SHA, check_prefix, require


def witness(original, recovery, mirror=None):
    result=check_prefix(original,recovery,PREFIX_SHA)
    relative=Path("escrow")/f"seed-{LAST}"/KD/"fit-attempts.jsonl"
    original_raw=(original/relative).read_bytes()
    recovered_raw=(recovery/relative).read_bytes()
    segments=recovered_raw.splitlines(keepends=True)
    require(len(segments)==127 and all(part.endswith(b"\n") for part in segments),
            "Not an original complete newline-delimited 127-row journal")
    recovered_prefix=b"".join(segments[:31])
    first=sha256(original_raw).hexdigest()
    second=sha256(recovered_prefix).hexdigest()
    require(first==second==PREFIX_SHA and original_raw==recovered_prefix,"Raw prefix custody failed")
    third=None
    if mirror is not None:
        require(mirror.resolve()!=original.resolve(),"Original and independent mirror must have distinct paths")
        mirror_raw=(mirror/relative).read_bytes()
        third=sha256(mirror_raw).hexdigest()
        require(third==PREFIX_SHA and original_raw==mirror_raw,"Independent original mirror differs")
    result.update(schema="W2-SMALL-R1-C-R2-prefix-custody-v1",seed=LAST,arm=KD,normalized_line_endings=False,
                  original_bytes=len(original_raw),recovered_first_31_bytes=len(recovered_prefix),
                  actual_preserved_source_sha256=first,actual_recovered_first_31_sha256=second,
                  independently_mounted_mirror_sha256=third,recovered_complete_kd_trace_sha256=sha256(recovered_raw).hexdigest(),
                  original_prefix_raw_line_count=31,additional_recovery_raw_line_count=96,
                  scientific_endpoint_files_opened=0)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original",type=Path,required=True)
    parser.add_argument("--recovery",type=Path,required=True)
    parser.add_argument("--mirror",type=Path)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    for src in (args.original,args.recovery,args.mirror):
        if src is not None:
            require(not args.output.resolve().is_relative_to(src.resolve()),"Receipt destination cannot modify source")
    result=witness(args.original,args.recovery,args.mirror)
    with args.output.open("x",encoding="utf8",newline="\n") as stream:
        stream.write(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+"\n")
    print("masked_prefix_custody_written")
