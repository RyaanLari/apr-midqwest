"""Exhaustively screen fixed-length integer sequences and reconstruct owned target unions."""
import argparse
import gzip
import itertools
import platform
import re
import subprocess
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from inputs import NAMES, digest, dump, load
import numpy as np
import psutil
import tokenizers


def windows(tokens, docs, size):
    # Doubling constructs the polynomial fingerprint for each length power of two.
    # Entries whose windows would cross a document boundary are masked before sorting.
    h = tokens.astype(np.uint64) + 1
    stride = 1
    base = 1000003
    while stride < size:
        scale = np.uint64(pow(base, stride, 1 << 64))
        h = h[:-stride] * scale + h[stride:]
        stride *= 2
    valid = np.ones(len(h), dtype=bool)
    for d in docs:
        end = d.start + d.length
        valid[max(d.start, end-size+1):end] = False
    pos = np.flatnonzero(valid).astype(np.uint32)
    return pos, h[pos]


def find_sequences(tokens, docs, size, collision_fixture=False):
    positions, h = windows(tokens, docs, size)
    if collision_fixture:
        h[:] = 0
    order = h.argsort(kind="quicksort")
    positions = positions[order]
    h = h[order]
    del order
    starts = np.array([d.start for d in docs], dtype=np.int64)
    lane_bounds = [max(d.start+d.length for d in docs if d.lane==i) for i in sorted({d.lane for d in docs})]
    lanes = np.searchsorted(lane_bounds, positions, side="right").astype(np.uint8)
    changes = (lanes[1:] != lanes[:-1]) & (h[1:] == h[:-1])
    candidates = np.unique(h[:-1][changes])
    left = np.searchsorted(h, candidates)
    right = np.searchsorted(h, candidates, side="right")
    yield {"all_windows":len(h), "candidate_buckets":len(candidates)}
    for lo, hi in zip(left, right):
        exact = defaultdict(list)
        for idx in positions[lo:hi]:
            i = int(idx)
            d = int(starts.searchsorted(i, side="right"))-1
            assert docs[d].start <= i and i+size <= docs[d].start+docs[d].length
            key = tokens[i:i+size].astype("<u2",copy=False).tobytes()
            exact[key].append((d,i-docs[d].start))
        for key, occ in sorted(exact.items()):
            if len({docs[d].lane for d,_ in occ})>1:
                yield key, sorted(occ)


PATTERN = re.compile(r"<[^>]*>|&(?:#[0-9]+|#x[0-9a-fA-F]+|[A-Za-z]+);|(?<!\w)N(?!\w)|@[.,-]@")
def shape(text):
    return len(set(re.findall(r"[^\W\d_]+",PATTERN.sub(" ",text).casefold(),flags=re.UNICODE)))<=2


def classify(fmt, groups, sides):
    if fmt:
        return "formatting_heavy"
    if len(groups)>=10:
        return "recurrent_10plus_groups"
    if len(groups)==2 and all(len(s)==1 for s in sides):
        return "one_group_each"
    return "other_repeated"


def union(starts, size):
    """Intervals of actually owned indices plus terminal targets, in local coordinates."""
    starts = sorted(set(starts))
    intervals = []
    for start in starts:
        lo, hi = start+1, start+size
        if intervals and lo<=intervals[-1][1]:
            intervals[-1][1]=max(intervals[-1][1],hi)
        else:
            intervals.append([lo,hi])
    return intervals, len(starts)


def summarize(docs, ledger, size):
    rows = []
    labels = ("formatting_heavy","recurrent_10plus_groups","one_group_each","other_repeated")
    for a,b in itertools.combinations(range(6),2):
        for recipient, donor in ((a,b),(b,a)):
            for recipient_selected, donor_selected in ((False,False),(True,False),(True,True)):
                touched = defaultdict(list)
                classes = Counter()
                for row in ledger:
                    occ = row["occ"]
                    hits = [(d,s) for d,s in occ if docs[d].lane==recipient and (not recipient_selected or docs[d].selected)]
                    give = {d for d,_ in occ if docs[d].lane==donor and (not donor_selected or docs[d].selected)}
                    if not hits or not give:
                        continue
                    groups = {(NAMES[docs[d].lane].split(".")[0],docs[d].group) for d,_ in occ}
                    sides = [{docs[d].group for d,_ in hits},{docs[d].group for d in give}]
                    classes[classify(row["formatting"],groups,sides)]+=1
                    for d,s in hits:
                        touched[d].append(s)
                counts={k:0 for k in ("unique_documents","physical_documents","unique_targets","physical_targets","unique_completions","physical_completions")}
                id_bytes = []
                for i,starts in sorted(touched.items(),key=lambda x:docs[x[0]].text):
                    d=docs[i]
                    ranges,completions=union(starts,size)
                    inside=sum(y-x for x,y in ranges)
                    assert all(1<=x<y<=d.length for x,y in ranges)
                    multiplicity=d.selected if recipient_selected else d.physical
                    for weight,m in (("unique",1),("physical",multiplicity)):
                        counts[weight+"_documents"]+=m
                        counts[weight+"_targets"]+=m*inside
                        counts[weight+"_completions"]+=m*completions
                    # Identifies the canonical (document, index) keys, without printing source passages.
                    id_bytes.extend(f"{d.text}\t{x}\t{y}\n" for x,y in ranges)
                rows.append({"recipient":NAMES[recipient],"donor":NAMES[donor],
                     "recipient_p1":recipient_selected,"donor_p1":donor_selected,
                     "unique_span_keys":sum(classes.values()),"classes":{k:classes[k] for k in labels},
                     "recipient_groups":len({docs[i].group for i in touched}),
                     "matched_target_ranges_sha256":digest("".join(id_bytes).encode()),**counts})
    return rows


def fixture():
    from inputs import Doc
    seq=[[2,3,4,5,6,7,2,3,4,5],[0,2,3,4,5,9],[5,6,7,8],[8,9],[8,9,0]]
    docs=[]
    offs=0
    for i,t in enumerate(seq):
        docs.append(Doc(min(i,2),str(i),str(i),offs,len(t),2 if i==0 else 1,1))
        offs+=len(t)
    tokens=np.concatenate([np.asarray(v,dtype=np.uint16) for v in seq])
    def matches(force):
        it=find_sequences(tokens,docs,4,force);next(it)
        return {tuple(np.frombuffer(k,dtype="<u2").tolist()):v for k,v in it}
    expected={(2,3,4,5):[(0,0),(0,6),(1,1)]}
    assert matches(False)==matches(True)==expected
    assert union([0,1,1,6],4)==([[1,5],[7,10]],3)
    print("boundary, forced-collision, repeated and overlapping target controls passed",flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("canonical",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    proc=psutil.Process()
    proc.cpu_affinity([6])
    start=time.perf_counter()
    now=lambda:datetime.now(timezone.utc).isoformat()
    t0=now()
    fixture()
    a.out.mkdir(exist_ok=False)
    identity={"commit":subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
              "tracked_dirty":subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],text=True).strip(),
              "pid":proc.pid,"affinity":proc.cpu_affinity(),"numpy":np.__version__,"tokenizers":tokenizers.__version__,
              "python":platform.python_version(),"utc":t0}
    dump(a.out/"started.json",identity)
    docs,tokens,tok,denoms,hashes=load(a.canonical)
    dump(a.out/"sources.json",{"input_sha256":hashes,"denominators":denoms,"documents":len(docs),"tokens":len(tokens)})
    from json import dumps
    def write_lines(file,rows):
        with gzip.GzipFile(filename=str(file),mode="wb",compresslevel=6,mtime=0) as f:
            for row in rows:
                f.write((dumps(row,separators=(",",":"),sort_keys=True)+"\n").encode())
    write_lines(a.out/"document-index.jsonl.gz",({"index":i,"lane":NAMES[d.lane],"normalized_sha256":d.text,
               "source_group":d.group,"length":d.length,"physical":d.physical,"p1_physical":d.selected} for i,d in enumerate(docs)))
    for size in (32,64):
        it=find_sequences(tokens,docs,size)
        stats=next(it)
        hits=[]
        for key,occ in it:
            text=tok.decode(np.frombuffer(key,dtype="<u2").astype(int).tolist(),skip_special_tokens=False)
            hits.append({"token_sha256":digest(key),"utf8_decoded_sha256":digest(text.encode()),"formatting":shape(text),"occ":occ})
        hits.sort(key=lambda r:r["token_sha256"])
        write_lines(a.out/f"matches-{size}.jsonl.gz",hits)
        rows=summarize(docs,hits,size)
        dump(a.out/f"matrix-{size}.json",{"length":size,"screen":stats,"multiple_lane_verified_keys":len(hits),"directions":rows})
        print("span",size,stats,"verified",len(hits),"peak",proc.memory_info().peak_wset,flush=True)
    dump(a.out/"finished.json",{**identity,"finished_utc":now(),"wall_s":time.perf_counter()-start,
         "peak_working_set_bytes":proc.memory_info().peak_wset,"cpu_seconds":sum(proc.cpu_times()[:2]),"status":"complete"})


if __name__=="__main__":
    main()
