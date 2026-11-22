"""IMDb custody proof from the original URL lists and the mirror's text column."""
import argparse
from collections import Counter, defaultdict
import gzip
import hashlib
import json
from pathlib import Path, PurePosixPath
import re
import tarfile
from urllib.parse import urlparse
from verify_language_custody import key, documents, sha, salt, bucket

ORIGINAL = "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
HF = {"train":"db47d16b5c297cc0dd625e519c81319c24c9149e70e8496de5475f6fa928342c",
      "test":"b52e26e2f872d282ffac460bf9770b25ac6f102cda0e6ca7158df98c94e8b3da"}


def main(archive, train, test, output):
    assert archive.stat().st_size == 84125825 and sha(archive.read_bytes()) == ORIGINAL
    movie_by_index, digest_by_index = {}, {}
    with tarfile.open(archive, "r|gz") as stream:
        for entry in stream:
            stream.members.clear()
            parts = PurePosixPath(entry.name).parts
            if not entry.isfile() or parts[0] != "aclImdb" or parts[1] not in HF:
                continue
            split = parts[1]
            if len(parts)==3 and parts[2] in ("urls_neg.txt","urls_pos.txt"):
                lane = parts[2][5:8]
                with stream.extractfile(entry) as handle:
                    lines = handle.read().decode().splitlines()
                assert len(lines)==12500
                for i,url in enumerate(lines):
                    parsed = urlparse(url)
                    assert parsed.hostname in ("www.imdb.com","imdb.com")
                    match = re.search(r"/title/(tt[0-9]+)/",parsed.path)
                    assert match
                    ident = (split,lane,i)
                    assert ident not in movie_by_index
                    movie_by_index[ident] = match[1]
            elif len(parts)==4 and parts[2] in ("neg","pos") and parts[3].endswith(".txt"):
                # The opaque lower directory is used only for indexing its URL list. Filename suffixes are ignored.
                ident = (split,parts[2],int(parts[3].split("_",1)[0]))
                with stream.extractfile(entry) as handle:
                    content = handle.read()
                assert ident not in digest_by_index
                digest_by_index[ident]=(key(content.decode("utf-8")),sha(content))
    assert len(movie_by_index) == 50000 and movie_by_index.keys()==digest_by_index.keys()
    # Normalized contents are indivisible. Therefore unioning every subject attached to a normalized content
    # gives exactly the same connected components irrespective of which byte-identical row is assigned first.
    links = defaultdict(set)
    counts = Counter()
    exact = Counter()
    movie_splits = defaultdict(set)
    movie_for_byte = defaultdict(set)
    provenance = {}
    for (split,cls,i), movie in movie_by_index.items():
        norm, binary = digest_by_index[split,cls,i]
        links[norm].add(movie)
        links[movie].add(norm)
        movie_splits[movie].add(split)
        counts[split,norm] += 1
        exact[split,binary] += 1
        movie_for_byte[split,binary].add(movie)
    rows = {}
    mapped_counts = Counter()
    mapped_exact = Counter()
    for split,path in (("train",train),("test",test)):
        assert sha(path.read_bytes()) == HF[split]
        for ident,txt in documents("imdb",split,path):
            k = key(txt)
            rows[ident] = (k, "dev" if split=="train" and int(k[:16],16)%10==0 else split)
            mapped_counts[split,k] += 1
            binary = sha(txt.encode())
            mapped_exact[split,binary] += 1
            provenance[ident] = sorted("imdb-title:"+m for m in movie_for_byte[split,binary])
    assert len(rows)==50000 and counts==mapped_counts and mapped_exact==exact
    component = {}
    visited = set()
    unique = set(k for k,_ in rows.values())
    for k in sorted(unique):
        if k in visited:
            continue
        queue=[k]
        while queue:
            node=queue.pop()
            if node in visited:
                continue
            visited.add(node)
            if node in unique:
                component[node] = k
            queue.extend(links[node]-visited)
    assert component.keys()==unique
    parts=defaultdict(set)
    for k,s in rows.values():
        parts[component[k]].add(s)
    groups=defaultdict(lambda:defaultdict(list))
    raw=Counter()
    assigned={}
    for ident,(k,s) in rows.items():
        g=component[k]
        if (s=="test" and parts[g]!={"test"}) or (s=="dev" and "train" in parts[g]):
            lane="excluded_known_overlap"
        elif s!="test":
            lane=s
        elif bucket("qrkd-PROTO001-v1-confirm-groups","imdb",g)<4000:
            lane="rep"
        else:
            b=bucket("qrkd-PROTO001-v1-confirm-lanes","imdb",g)
            lane="core" if b<6000 else "extension" if b<8000 else "transfer"
        groups[lane][g].append(ident)
        raw[s,lane]+=1
        assigned[ident]={"id":ident,"content":k,"split":s,"component":g,"lane":lane,"provenance":provenance[ident]}
    selected={}
    for lane in ("train","dev","rep","core","extension","transfer"):
        rank=sorted(groups[lane],key=lambda g:(salt("qrkd-PROTO001-v1-confirm-rank","imdb",g),g))
        cap=256 if lane=="train" else len(rank) if lane=="rep" else 32
        selected[lane]=[i for g in rank[:cap] for i in sorted(groups[lane][g])]
    if output:
        expected=json.loads((output/"imdb.selected.json").read_bytes())
        assert selected==expected
        with gzip.open(output/"imdb.rows.jsonl.gz","rt",encoding="utf8") as f:
            actual=[json.loads(line) for line in f]
        assert len(actual)==len(rows) and set(a["id"] for a in actual)==set(rows)
        assert all(a==assigned[a["id"]] for a in actual)
    return {"original_sha256":ORIGINAL,"rows":len(rows),"normalized_groups":len(unique),
            "normalized_multiplicities_match_all":True,"max_exact_multiplicity_matching_rows":sum((mapped_exact&exact).values()),
            "movie_ids":len(movie_splits),"movie_ids_shared_by_published_splits":sum(len(v)>1 for v in movie_splits.values()),
            "components":len(parts),"split_lane_counts":{" / ".join(k):v for k,v in sorted(raw.items())},
            "selected_rows":{k:len(v) for k,v in selected.items()},
            "ordered_selected_digest":sha(json.dumps(selected,sort_keys=True,separators=(",",":")).encode()),
            "producer_rows_matched":len(rows) if output else None,"model_calls":0,"labels_read":0,"releases":0}


if __name__=="__main__":
    p=argparse.ArgumentParser()
    for name in ("archive","train","test"):
        p.add_argument(name,type=Path)
    p.add_argument("--candidate",type=Path)
    a=p.parse_args()
    print(json.dumps(main(a.archive,a.train,a.test,a.candidate),indent=2))
