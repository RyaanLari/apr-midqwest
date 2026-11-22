"""Join the pinned IMDb source release to identity-only P1 rows and materialize training documents."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

from research.custody.ledger import file_hash, write_json, write_namespace
from workstreams.classical_baselines.language_sources.sources import parquet_rows
from workstreams.reviewer.proto001 import rules

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "research/evidence/custody/v1/language"
ARCHIVE_HASH = "c40f74a18d3b61f90feba1e17730e0d38e8b97c05fde7008942e91923d1658fe"
REVIEWS = re.compile(r"aclImdb/(train|test)/(pos|neg)/([0-9]+)_[0-9]+\.txt")
LISTS = re.compile(r"aclImdb/(train|test)/urls_(pos|neg)\.txt")
TITLE = re.compile(r"https?://(?:www\.)?imdb\.com/title/(tt[0-9]+)(?:/[^\s]*)?/?", re.I)


def digest(blob):
    return hashlib.sha256(blob).hexdigest()


def verify(condition, message):
    if not condition:
        raise ValueError(message)


def source_rows(path):
    verify(path.stat().st_size == 84125825 and file_hash(path) == ARCHIVE_HASH, "Original archive fingerprint differs")
    contents, subjects = {}, {}
    with tarfile.open(path, "r|gz") as archive:
        for member in archive:
            archive.members.clear()
            match = REVIEWS.fullmatch(member.name)
            index = LISTS.fullmatch(member.name)
            if not (match or index):
                continue
            verify(member.isreg() and 0 < member.size <= 2_000_000, "Selected source member is invalid")
            with archive.extractfile(member) as stream:
                raw = stream.read()
            verify(len(raw) == member.size, "Truncated source member")
            if match:
                split, bucket, local = match.groups()
                key = split, bucket, int(local)
                verify(key not in contents, "Duplicate original review index")
                contents[key] = digest(raw), rules.text_key(raw.decode("utf8"))
            else:
                key = index.groups()
                verify(key not in subjects, "Duplicate URL index")
                urls = raw.decode("utf8").splitlines()
                verify(len(urls) == 12500, "Unexpected URL-list cardinality")
                links = [TITLE.fullmatch(url) for url in urls]
                verify(all(links), "Unresolved review subject")
                subjects[key] = [m.group(1).lower() for m in links]
    verify(len(subjects) == 4 and len(contents) == 50000, "Incomplete original release")
    groups = {"train": defaultdict(list), "test": defaultdict(list)}
    for (split, bucket), links in subjects.items():
        for i, movie in enumerate(links):
            exact, norm = contents[(split, bucket, i)]
            groups[split][norm].append((exact, movie))
    return groups


def hf_records(path, split, expected):
    verify(file_hash(path) == expected, "HF source fingerprint differs")
    by_norm, texts = defaultdict(list), {}
    for i, doc in enumerate(parquet_rows(path, ["text"])):
        text = doc["text"]
        identity = f"imdb:published-{split}:row{i}"
        key = rules.text_key(text)
        by_norm[key].append((identity, digest(text.encode("utf8"))))
        if split == "train":
            texts[identity] = text
    verify(sum(map(len, by_norm.values())) == 25000, "Incomplete HF release")
    return by_norm, texts


def join_split(split, originals, transport):
    verify(originals.keys() == transport.keys(), "Missing normalized review groups across transports")
    stats = Counter()
    rows = []
    for norm, targets in transport.items():
        original = originals[norm]
        verify(len(targets) == len(original), "Normalized review multiplicity differs")
        by_exact = defaultdict(list)
        for exact, movie in original:
            by_exact[exact].append(movie)
        query = Counter(exact for _, exact in targets)
        # Without reliable original row ordering, multiple plausible subjects are joined conservatively.
        residual = {movie for exact, movies in by_exact.items() if len(movies) > query[exact] for movie in movies}
        stats["normalized_duplicate_rows"] += len(targets) if len(targets) > 1 else 0
        for ident, exact in targets:
            exact_links = by_exact.get(exact, [])
            if len(exact_links) == query[exact]:
                movies = set(exact_links)
                stats["multiplicity_matched_exact_rows"] += 1
            else:
                movies = set(exact_links)
                if len(exact_links) < query[exact]:
                    movies |= residual
                stats["normalized_residual_or_ambiguous_rows"] += 1
            verify(movies, "Review without surviving subject provenance")
            if len(movies) > 1:
                stats["multiple_plausible_subject_rows"] += 1
            lane = "dev" if split == "train" and int(norm[:16], 16) % 10 == 0 else split
            rows.append({"id": ident, "split": lane, "content": norm,
                         "provenance": sorted("imdb-title:" + movie for movie in movies)})
    rows.sort(key=lambda row:int(row["id"].rsplit("row",1)[1]))
    stats["rows"] = len(rows)
    return rows, dict(stats)


def old_membership(inputs):
    with gzip.open(V1/"imdb.rows.jsonl.gz", "rt", encoding="utf8") as data:
        old = {entry["id"]:entry for entry in map(json.loads, data)}
    verify(set(old) == {r["id"] for r in inputs}, "Physical source row identity differs from v1")
    for r in inputs:
        for field in ("split", "content"):
            verify(old[r["id"]][field] == r[field], "v1 physical content/split changed")
    return old


def summarize_change(old, assigned, selected):
    before = json.loads((V1/"imdb.selected.json").read_bytes())
    changed = Counter((old[k]["lane"], v["lane"]) for k,v in assigned.items() if old[k]["lane"] != v["lane"])
    prior_lanes = defaultdict(set)
    for k,v in assigned.items():
        if old[k]["lane"] != "excluded_known_overlap":
            prior_lanes[v["component"]].add(old[k]["lane"])
    return {
        "old_unique_components":len({v["component"] for v in old.values()}),
        "old_lane_counts":dict(sorted(Counter(r["lane"] for r in old.values()).items())),
        "physical_rows_changing_lane":sum(changed.values()),
        "changed_lane_transitions":{a+" -> "+b:n for (a,b),n in sorted(changed.items())},
        "new_components_previously_in_multiple_eligible_lanes":sum(len(v)>1 for v in prior_lanes.values()),
        "old_new_selected_rows":{
            lane:{"old":len(before[lane]),"new":len(ids),"intersection":len(set(ids)&set(before[lane]))}
            for lane,ids in selected.items()},
    }


def write_training_packet(output, selected, texts, assigned):
    files = {}
    for lane in ("train","dev"):
        path = output/f"imdb.{lane}.jsonl"
        with path.open("x",encoding="utf8",newline="\n") as stream:
            for ident in selected[lane]:
                verify(ident.startswith("imdb:published-train:") and assigned[ident]["lane"]==lane,
                       "A selected fitting document falls outside its lane")
                record = {"document_id":ident, "source_group":assigned[ident]["component"],
                          "split":"train" if lane=="train" else "validation", "text":texts[ident]}
                stream.write(json.dumps(record, ensure_ascii=False, separators=(",",":"))+"\n")
        files[path.name] = file_hash(path)
    return files


def audit(archive, train, test, output):
    original=source_rows(archive)
    v1=json.loads((V1/"language-manifest.json").read_bytes())["namespaces"]["imdb"]
    for name in ("imdb.selected.json","imdb.rows.jsonl.gz"):
        verify(file_hash(V1/name)==v1["files"][name], "v1 evidence has changed")
    digests=v1["sources"].copy()
    digests["aclImdb_v1.tar.gz"]=ARCHIVE_HASH
    all_rows, join, movies, texts = [], {}, {}, {}
    for split, path in (("train",train),("test",test)):
        groups, training = hf_records(path,split,digests[f"imdb-{split}.parquet"])
        texts.update(training)
        inputs, stats = join_split(split,original[split],groups)
        all_rows.extend(inputs)
        movies[split] = {m for pairs in original[split].values() for _,m in pairs}
        join[split] = stats
    old=old_membership(all_rows)
    assigned=rules.allocation("imdb",all_rows)
    output.mkdir(parents=True,exist_ok=False)
    manifest=write_namespace(output,"imdb",all_rows,digests,vision=False,include_test=True)
    selected=json.loads((output/"imdb.selected.json").read_bytes())
    components=defaultdict(lambda:defaultdict(set))
    for ident,r in assigned.items():
        if r["lane"]!="excluded_known_overlap":
            components[r["component"]][r["lane"]].add(ident)
    verify(all(len(lanes)==1 for lanes in components.values()), "An eligible component crosses lanes")
    for lane,ids in selected.items():
        selected_groups={assigned[i]["component"] for i in ids}
        all_members={i for g in selected_groups for i in components[g][lane]}
        verify(len(ids)==len(set(ids)) and set(ids)==all_members, "Incomplete selected group")
    manifest["files"].update(write_training_packet(output,selected,texts,assigned))
    shared_content=original["train"].keys() & original["test"].keys()
    conclusions={
        "protocol":"PROTO-001-IMDB-G2","code":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip(),
        "utc":datetime.now(timezone.utc).isoformat(),"join":join,"original_movie_count":{k:len(v) for k,v in movies.items()},
        "movie_ids_shared_by_original_published_splits":len(movies["train"]&movies["test"]),
        "normalized_reviews_shared_by_published_splits":len(shared_content),
        "published_test_rows_in_cross_split_normalized_reviews":sum(len(original["test"][k]) for k in shared_content),
        "published_test_rows_excluded_by_component":sum(assigned[r["id"]]["lane"]=="excluded_known_overlap" for r in all_rows if r["split"]=="test"),
        "published_train_preliminary_dev_rows_excluded_by_component":sum(assigned[r["id"]]["lane"]=="excluded_known_overlap" for r in all_rows if r["split"]=="dev"),
        "change":summarize_change(old,assigned,selected),"namespace":manifest,
        "official_output":"identities, source groups and eligibility only","hf_columns_read":["text"],
        "target_labels_exported":0,"official_model_calls":0,"official_scored_reviews":0,
        "limits":["Archive URL ownership supplies movie, not reviewer identities.","Unknown public teacher pretraining exposure persists."]}
    write_json(output/"manifest.json",conclusions)
    print(json.dumps({k:conclusions[k] for k in ("join","original_movie_count","movie_ids_shared_by_original_published_splits","change")}))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("archive","train","test","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    audit(a.archive,a.train,a.test,a.output)
