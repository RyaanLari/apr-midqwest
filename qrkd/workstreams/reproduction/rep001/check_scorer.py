"""Exercise locked-scoring byte boundaries and integer inference on non-official fixtures."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import pickle
import struct
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .lane_images import AccessLog, CIFAR_HEADER, CIFAR_LABELS, assemble, check_ids, id_hash, read_cifar, read_mnist, sha
from .paired_analysis import summarize
from .queue import CONFIG, trials
from .score_release import EPISODE, ID_FILES, common_root, finality, load_model, preflight, score_rows, signed_ids, signed_inputs


def denied(fn):
    try:
        fn()
    except (ValueError,FileExistsError):
        return
    raise AssertionError("Expected rejection")


class Guarded(io.BytesIO):
    def __init__(self, payload, permit):
        super().__init__(payload)
        self.permit=permit

    def read(self,size=-1):
        if not self.permit(self.tell(),size):
            raise AssertionError(f"Guard blocked unselected range {self.tell()} + {size}")
        return super().read(size)


def lock(ids,images):
    return {"physical_test_row_count":len(ids),"ordered_numeric_ids_u32be_sha256":id_hash(ids),
            "ordered_component_bytes_sha256":sha(b"".join(hashlib.sha256(images[i].tobytes()).digest() for i in ids))}


def mnist_test():
    n=10
    images=np.arange(n*784,dtype=np.uint8).reshape(n,1,28,28)
    labels=np.arange(n,dtype=np.uint8)
    ids=[9,1,5,0]
    values=struct.pack(">4I",2051,n,28,28)+images.tobytes()
    targets=struct.pack(">2I",2049,n)+labels.tobytes()
    allowed_x={(0,16)}|{(16+i*784,784) for i in ids}
    allowed_y={(0,8)}|{(8+i,1) for i in ids}
    log=AccessLog()
    x,y=read_mnist(Guarded(values,lambda pos,size:(pos,size) in allowed_x),
                   Guarded(targets,lambda pos,size:(pos,size) in allowed_y),ids,log,n)
    log.exact_coverage(ids)
    assert y==ids and all(blob==images[i].tobytes() for blob,i in zip(x,ids))
    rec=lock(ids,images)
    with TemporaryDirectory() as folder:
        paths=[Path(folder)/name for name in ("synthetic-images.idx","synthetic-labels.idx")]
        paths[0].write_bytes(values)
        paths[1].write_bytes(targets)
        (actual,classes),audit=assemble("mnist",ids,rec,paths,domain_count=n)
        np.testing.assert_array_equal(actual,images[ids])
        np.testing.assert_array_equal(classes,labels[ids])
        denied(lambda:assemble("mnist",ids[::-1],rec,[],domain_count=n))
        denied(lambda:assemble("mnist",[ids[0]]*4,rec,[],domain_count=n))
        denied(lambda:assemble("mnist",ids,{**rec,"ordered_component_bytes_sha256":"f"*64},paths,domain_count=n))
    # Predict class zero for all rows. The selected fixture has one such target.
    class ZeroClassifier(torch.nn.Module):
        def forward(self, inputs):
            result=inputs.new_zeros((len(inputs),10))
            result[:,0]=1
            return result
    scored=score_rows(ZeroClassifier(),actual,classes,ids,batch_size=3)
    assert scored["correct"]==1 and scored["examples"]==4 and scored["ordered_ids_sha256"]==id_hash(ids)
    return {"selected_ids":ids,"guarded_image_ranges":len(allowed_x),"guarded_label_ranges":len(allowed_y),
            "hit_check":scored,"access_range_log_sha256":audit["range_log_sha256"]}


def cifar_training(directory):
    path=directory/"cifar-10-batches-py/data_batch_1"
    raw=path.read_bytes()
    assert sha(raw)=="54636561a3ce25bd3e19253c6b0d8538147b0ae398331ac4a2d86c6d987368cd"
    decoded=pickle.loads(raw,encoding="bytes")  # Verified public training fixture only.
    images=decoded[b"data"]
    all_labels=decoded[b"labels"]
    ids=[9999,0,1000,999,3001,6000]
    first=raw.index(CIFAR_LABELS)+len(CIFAR_LABELS)
    start=raw.index(b"tb\x89T"+struct.pack("<I",10000*3072))+8
    rows={(start+i*3072,3072) for i in ids}
    labels={(first+2*i+(i//1000)*2,2) for i in ids}
    breaks={(first+2000*k+2*(k-1),2) for k in range(1,10)}
    def permit(pos,size):
        end=pos+size
        if end<=first or (pos>=first+20018 and end<=start):
            return True
        return (pos,size) in (rows|labels|breaks)
    log=AccessLog()
    x,y=read_cifar(Guarded(raw,permit),ids,log)
    log.exact_coverage(ids)
    assert [images[i].tobytes() for i in ids]==x and [all_labels[i] for i in ids]==y
    (array,targets),audit=assemble("cifar10",ids,lock(ids,images),[path])
    np.testing.assert_array_equal(array.reshape(len(ids),3072),images[ids])
    assert targets.tolist()==y
    return {"source":"official TRAIN batch 1","selected_rows":ids,"pixels_bytes":audit["pixels_bytes"],
            "label_frame_bytes":audit["label_frame_bytes"],"metadata_bytes":audit["metadata_bytes"],
            "guarded_ranges_sha256":audit["range_log_sha256"],"ordered_id_sha256":id_hash(ids)}


def inference_test():
    conf=json.loads(CONFIG.read_bytes())
    output={}
    for difference,expected in ((0,"unresolved"),(1,"above_material_threshold"),(-1,"below_material_threshold")):
        fixtures=[]
        for j in trials(conf):
            if j["dataset"]!="mnist" or j["name"] not in ("rkd","qrkd_full_r1"):
                continue
            hits=5000+((100+difference) if j["name"]=="qrkd_full_r1" else 0)
            fixtures.append({"trial_id":j["trial_id"],"epoch":10,"population":"replication_bucket","examples":10000,
                             "correct":hits,"endpoint_sha256":"f"*64,"population_sha256":"a"*64,
                             "initial_state_sha256":"b"*64,"teacher_state_sha256":"c"*64})
        r=summarize(fixtures,"replication_bucket",conf)["datasets"]["mnist"]["contrasts"]["qrkd_full_r1_minus_rkd"]
        assert r["materiality_decision"]==expected
        output[str(difference)]=r["materiality_decision"]
    return output


def main():
    p=argparse.ArgumentParser()
    p.add_argument("training_directory",type=Path)
    p.add_argument("open_queue",type=Path)
    p.add_argument("output",type=Path)
    args=p.parse_args()
    marker=common_root()/"artifacts"/EPISODE
    before=marker.exists()
    release=signed_inputs()
    # Preflight cannot reserve an episode. This particular integration fixture expects a still-open panel.
    try:
        preflight(args.open_queue,release)
    except ValueError as exc:
        err=str(exc)
        assert err.startswith("Panel is still open with ")
    else:
        raise AssertionError("Use an incomplete development queue for the open-panel fixture")
    assert before==marker.exists()
    denied(lambda:finality(["missing"],"x",{}))
    assert finality([],"x",None)=="all_registered_endpoints"
    denied(lambda:check_ids([99],{"physical_test_row_count":1,"ordered_numeric_ids_u32be_sha256":id_hash([99])},10))
    signed_views={ds:{"count":len(signed_ids(common_root(),release,ds)),"file_sha256":ID_FILES[ds]}
                  for ds in ID_FILES}
    job=next(j for j in trials(json.loads(CONFIG.read_bytes())) if j["dataset"]=="mnist" and j["role"]=="teacher")
    endpoint=json.loads((args.open_queue/job["trial_id"]/"manifest.json").read_bytes())["details"]["final_checkpoint"]
    trained=load_model(args.open_queue,job,endpoint)
    denied(lambda:load_model(args.open_queue,{**job,"teacher_seed":0},endpoint))
    denied(lambda:load_model(args.open_queue,job,{**endpoint,"sha256":"0"*64}))
    artificial=np.arange(4*28*28,dtype=np.uint8).reshape(4,1,28,28)
    synthetic=score_rows(trained,artificial,[0,1,2,3],[0,1,2,3])
    assert synthetic["examples"]==4
    outcome={"signed_identity_views":signed_views,"checkpoint_on_synthetic":{"trial_id":job["trial_id"],
             "endpoint_sha256":endpoint["sha256"],"scores":synthetic},"release_status_after":"unchanged","official_model_calls":0,"official_image_or_label_reads":0,
             "mnist_fixture":mnist_test(),"cifar_training_fixture":cifar_training(args.training_directory),
             "integer_margin_fixture":inference_test(),"panel_gate":err}
    with args.output.open("x",encoding="utf8",newline="\n") as f:
        json.dump(outcome,f,indent=2,sort_keys=True)
        f.write("\n")


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main()
