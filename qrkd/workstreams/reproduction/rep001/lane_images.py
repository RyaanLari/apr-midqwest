"""Read only registered image/label ranges from fixed official MNIST or CIFAR file formats."""
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import struct

import numpy as np


def sha(data):
    return hashlib.sha256(data).hexdigest()


def id_hash(ids):
    return sha(b"".join(struct.pack(">I",i) for i in ids))


def check_ids(ids, lock, domain_count):
    if (not isinstance(ids,list) or not ids or any(type(i) is not int or not 0<=i<domain_count for i in ids)
        or len(set(ids))!=len(ids) or len(ids)!=lock["physical_test_row_count"]
        or id_hash(ids)!=lock["ordered_numeric_ids_u32be_sha256"]):
        raise ValueError("Scoring rows differ from the locked physical IDs or their order")


class AccessLog:
    def __init__(self):
        self.entries=[]

    def read(self, stream, offset, length, source, field, idx=None):
        stream.seek(offset)
        data=stream.read(length)
        if len(data)!=length:
            raise ValueError("Truncated source frame")
        self.entries.append([source,field,idx,offset,length])
        return data

    def exact_coverage(self, ids):
        for field in ("pixels","label"):
            seen=[row[2] for row in self.entries if row[1]==field]
            if seen!=ids:
                raise ValueError(f"Recorded {field} row accesses differ from locked row order")


def read_mnist(images,labels,ids,log,n):
    if log.read(images,0,16,"images","metadata")!=struct.pack(">4I",2051,n,28,28):
        raise ValueError("Unexpected IDX image magic/dimensions")
    if log.read(labels,0,8,"labels","metadata")!=struct.pack(">2I",2049,n):
        raise ValueError("Unexpected IDX label magic/count")
    x,y=[],[]
    for i in ids:
        x.append(log.read(images,16+784*i,784,"images","pixels",i))
        y.append(log.read(labels,8+i,1,"labels","label",i)[0])
    return x,y


# Verified byte frame of the original Toronto CIFAR Python2 batches. The 139 bytes
# describe NumPy reconstruction, dtype and the BINSTRING length; no sample bytes.
CIFAR_HEADER=b"\x80\x02}q\x01(U\x0bbatch_labelq\x02U"
CIFAR_LABELS=b"q\x03U\x06labelsq\x04]q\x05("
CIFAR_PIXELS=(b"U\x04dataq\x06cnumpy.core.multiarray\n_reconstruct\nq\x07cnumpy\nndarray\nq\x08"
              b"K\x00\x85U\x01b\x87Rq\t(K\x01M\x10'M\x00\x0c\x86cnumpy\ndtype\nq\nU\x02u1K\x00K\x01"
              b"\x87Rq\x0b(K\x03U\x01|NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK\x00tb\x89T\x00\xc0\xd4\x01")


def read_cifar(stream,ids,log):
    read=lambda off,size:log.read(stream,off,size,"batch","metadata")
    pos=len(CIFAR_HEADER)
    if read(0,pos)!=CIFAR_HEADER:
        raise ValueError("Unrecognized pinned CIFAR framing")
    length=read(pos,1)[0]
    descriptor=read(pos+1,length)
    if descriptor not in [b"testing batch 1 of 1",b"training batch 1 of 5",b"training batch 2 of 5",
                           b"training batch 3 of 5",b"training batch 4 of 5",b"training batch 5 of 5"]:
        raise ValueError("Unsupported CIFAR batch descriptor")
    start=pos+1+length
    if read(start,len(CIFAR_LABELS))!=CIFAR_LABELS:
        raise ValueError("CIFAR label frame differs from training fixture")
    first=start+len(CIFAR_LABELS)
    for chunk in range(1,10):
        if read(first+2000*chunk+2*(chunk-1),2)!=b"e(":
            raise ValueError("CIFAR label chunk boundary differs")
    data_header=first+20000+18
    if read(data_header,1+len(CIFAR_PIXELS))!=b"e"+CIFAR_PIXELS:
        raise ValueError("CIFAR pixel frame differs from the verified CHW source")
    pixels=data_header+1+len(CIFAR_PIXELS)
    x,y=[],[]
    for i in ids:
        label=log.read(stream,first+2*i+2*(i//1000),2,"batch","label",i)
        if label[0]!=ord("K") or label[1]>=10:
            raise ValueError("Invalid selected CIFAR label")
        y.append(label[1])
        x.append(log.read(stream,pixels+i*3072,3072,"batch","pixels",i))
    return x,y


def assemble(dataset,ids,lock,paths,*,domain_count=10000):
    check_ids(ids,lock,domain_count)
    log=AccessLog()
    with ExitStack() as stack:
        # Unbuffered I/O to avoid library read-ahead into an adjacent, unselected row.
        handles=[stack.enter_context(Path(p).open("rb",buffering=0)) for p in paths]
        if dataset=="mnist" and len(handles)==2:
            x,y=read_mnist(*handles,ids,log,domain_count)
            shape=(len(ids),1,28,28)
        elif dataset=="cifar10" and len(handles)==1 and domain_count==10000:
            x,y=read_cifar(handles[0],ids,log)
            shape=(len(ids),3,32,32)
        else:
            raise ValueError("Unsupported dataset/source-frame combination")
    log.exact_coverage(ids)
    if any(v>=10 for v in y):
        raise ValueError("Out-of-range selected label")
    components=sha(b"".join(hashlib.sha256(row).digest() for row in x))
    if components!=lock["ordered_component_bytes_sha256"]:
        raise ValueError("Selected image content differs from signed ordered group identities")
    arrays=np.frombuffer(b"".join(x),np.uint8).reshape(shape),np.array(y,np.int64)
    audit={"rows":len(ids),"ordered_ids_sha256":id_hash(ids),"ordered_component_bytes_sha256":components,
           "selected_label_u8_sha256":sha(bytes(y)),"raw_read_ranges":log.entries,
           "range_log_sha256":sha(json.dumps(log.entries,separators=(",",":")).encode()),
           "metadata_bytes":sum(row[4] for row in log.entries if row[1]=="metadata"),
           "pixels_bytes":sum(row[4] for row in log.entries if row[1]=="pixels"),
           "label_frame_bytes":sum(row[4] for row in log.entries if row[1]=="label")}
    return arrays,audit
