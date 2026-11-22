"""Bounded all-article exact 64-token matching and direct byte-window replay."""
from collections import defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from sources import sha
from audit import windows


@dataclass
class Bounds:
    start:int
    length:int


def graph(articles,width=64,force_collision=False):
    ids=sorted(articles)
    size=0
    bounds=[]
    for k in ids:
        n=len(articles[k]);bounds.append(Bounds(size,n));size+=n
    tokens=np.concatenate([articles[k] for k in ids]).astype("<u2",copy=False)
    starts=np.array([x.start for x in bounds],dtype=np.int64)
    pos,h=windows(tokens,bounds,width)
    if force_collision:
        h.fill(0)
    order=h.argsort(kind="quicksort");h=h[order];pos=pos[order]
    owner=np.searchsorted(starts,pos,side="right")-1
    duplicated=np.unique(h[1:][(h[:-1]==h[1:])&(owner[:-1]!=owner[1:])])
    edges={}
    identity_count=0
    for lo,hi in zip(h.searchsorted(duplicated),h.searchsorted(duplicated,side="right")):
        unique=defaultdict(dict)
        for j in range(lo,hi):
            ix=int(owner[j]);p=int(pos[j]);offset=p-bounds[ix].start
            assert offset>=0 and offset+width<=bounds[ix].length
            exact=tokens[p:p+width].tobytes()
            previous=unique[exact].get(ix)
            if previous is None or previous>offset:
                unique[exact][ix]=offset
        for raw,by_doc in unique.items():
            if len(by_doc)<2:
                continue
            identity_count+=1
            for left,right in combinations(sorted(by_doc),2):
                pair=(ids[left],ids[right])
                example=(by_doc[left],by_doc[right],sha(raw))
                if pair not in edges:
                    edges[pair]=[1,example]
                else:
                    edges[pair][0]+=1
                    edges[pair][1]=min(edges[pair][1],example)
    return edges,{"width":width,"physical_articles":len(ids),"article_bounded_windows":len(h),
                  "cross_document_hash_buckets_reverified":len(duplicated),
                  "distinct_cross_article_sequences":identity_count,"article_pairs":len(edges)}


def direct_replay(tokens,selected,donors,width=64):
    # Independent exact-byte lookups, no polynomial fingerprint or global sort.
    membership=defaultdict(set)
    def all_windows(v):
        raw=v.astype("<u2",copy=False).tobytes()
        return (raw[2*i:2*(i+width)] for i in range(len(v)-width+1))
    for ident in selected:
        for x in all_windows(tokens[ident]):
            membership[x].add(ident)
    cross={};sibling=set()
    for ident in sorted(donors):
        for i,x in enumerate(all_windows(tokens[ident])):
            for k in membership.get(x,()):
                cross.setdefault((k,ident),i)
    for owners in membership.values():
        sibling.update(combinations(sorted(owners),2))
    return {"exact_unique_selected_windows":len(membership),"foreign_W2_donor_articles":len(donors),
            "selected_to_W2_donor_pairs":len(cross),"selected_to_selected_pairs":len(sibling)}


def exercise():
    def v(x):return np.array(x,dtype="<u2")
    example={"a":v([1,2,3,4,5,6]),"b":v([9,8,3,4,5,6]),"c":v([6,7,8,9]),"d":v([1,2]),"e":v([3,4])}
    normal,meta=graph(example,4);forced,_=graph(example,4,True)
    assert normal==forced and list(normal)==[("a","b")] and normal["a","b"][1][:2]==(2,2)
    check=direct_replay(example,["a"],["b","c","d","e"],4)
    assert check["selected_to_W2_donor_pairs"]==1
    return {"forced_hash_collision_equal":True,"short_documents_no_cross_boundary_match":True,
            "direct_windows_pair_count":check["selected_to_W2_donor_pairs"],**meta}
