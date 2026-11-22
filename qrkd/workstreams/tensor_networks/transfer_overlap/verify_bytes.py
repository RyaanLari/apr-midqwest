"""Second exact scanner using byte-string set membership, independent of rolling fingerprints."""
import argparse
import gzip
import json
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from inputs import NAMES, digest, dump, load
import psutil


def source_windows(docs, token_bytes, lane, size):
    step = size * 2
    for i,d in enumerate(docs):
        if d.lane != lane or d.length < size:
            continue
        raw=token_bytes[d.start*2:(d.start+d.length)*2]
        for offset in range(0,len(raw)-step+1,2):
            yield raw[offset:offset+step], i, offset//2


def expected(raw, size, docs):
    with gzip.open(raw/f"matches-{size}.jsonl.gz","rt",encoding="utf8") as f:
        entries=[json.loads(line) for line in f]
    by_pair=defaultdict(dict)
    for row in entries:
        lanes=defaultdict(set)
        for d,s in row["occ"]:
            lanes[docs[d].lane].add((d,s))
        for a in lanes:
            for b in lanes:
                if a!=b:
                    by_pair[a,b][row["token_sha256"]]=lanes[a]|lanes[b]
    return entries, by_pair


def raw_piece_decoder(tok):
    # GPT-2's ByteLevel vocabulary assigns a printable Unicode symbol to every byte.
    original=list(range(33,127))+list(range(161,173))+list(range(174,256))
    symbols=original.copy()
    direct=len(original)
    for byte in range(256):
        if byte not in original:
            symbols.append(256+len(original)-direct)
            original.append(byte)
    table={chr(symbol):byte for symbol,byte in zip(symbols,original)}
    assert len(table)==256
    return lambda ids:bytes(table[ch] for token in ids for ch in tok.id_to_token(int(token)))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("raw",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    process=psutil.Process()
    process.cpu_affinity([6])
    t0=time.perf_counter()
    start=datetime.now(timezone.utc).isoformat()
    docs,tokens,tok,_,_=load(a.canonical)
    token_bytes=tokens.astype("<u2",copy=False).tobytes()
    raw_decode=raw_piece_decoder(tok)
    records={}
    order=sorted(range(6),key=lambda k:sum(d.length for d in docs if d.lane==k))
    for size in (32,64):
        entries,reference=expected(a.raw,size,docs)
        decoded=[]
        for row in entries:
            variants=set()
            for i,s in row["occ"]:
                d=docs[i]
                ids=tokens[d.start+s:d.start+s+size]
                rs=raw_decode(ids)
                variants.add(rs)
                assert digest(ids.astype("<u2",copy=False).tobytes())==row["token_sha256"]
                assert digest(rs.decode("utf8",errors="replace").encode())==row["utf8_decoded_sha256"]
            assert len(variants)==1
            decoded.append([row["token_sha256"],digest(variants.pop())])
        computed=[]
        for j,lane in enumerate(order[:-1]):
            queries={key for key,_,_ in source_windows(docs,token_bytes,lane,size)}
            for other in order[j+1:]:
                found=defaultdict(set)
                for key,d,s in source_windows(docs,token_bytes,other,size):
                    if key in queries:
                        found[key].add((d,s))
                if found:
                    for key,d,s in source_windows(docs,token_bytes,lane,size):
                        if key in found:
                            found[key].add((d,s))
                named={digest(k):v for k,v in found.items()}
                assert named==reference[lane,other], (size,NAMES[lane],NAMES[other],len(named),len(reference[lane,other]))
                computed.append({"lane_a":NAMES[lane],"lane_b":NAMES[other],"keys":len(named),
                                 "occurrences":sum(len(v) for v in named.values())})
            del queries
        records[str(size)]={"all_15_pairs":computed,"exact_decoded_byte_digests":decoded}
        print("independent complete byte membership",size,len(computed),flush=True)
    dump(a.out,{"start_utc":start,"completed_utc":datetime.now(timezone.utc).isoformat(),"wall_s":time.perf_counter()-t0,
               "pid":process.pid,"primary_started":json.loads((a.raw/"started.json").read_bytes()),"peak_bytes":process.memory_info().peak_wset,
               "all_pairs_and_all_positions_agree":True,"results":records})


if __name__=="__main__":
    main()
