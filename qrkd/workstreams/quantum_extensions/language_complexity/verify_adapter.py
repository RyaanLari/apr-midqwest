"""Check every coordinate of the native M1 bin adapter plus two live Huber pullbacks."""
import hashlib
import importlib
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
from zipfile import ZipFile

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
import torch
import verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
NATIVE = "de70cf1dd6c0f57ef59455a8eefe5c493c5d722e"
BINS, WIRES, WEIGHT = 32, 4, .025
PAIRS = [(0,1), (1,2), (0,1), (2,3)]


def impulse(h, feat, rel):
    b = h//BINS
    raw = torch.eye(h).reshape(1,h,h)
    metadata = [[feat.TokenKey("impulse","synthetic",i,i) for i in range(h)]]
    bins = feat.token_features(raw, metadata, layer="impulse").values
    wires = rel.prepare_rows(bins).reshape(h,BINS//WIRES,WIRES).sum(1)
    expected = torch.zeros(h,WIRES,dtype=torch.float64)
    ii = torch.arange(h)
    expected[ii,(ii//b) % WIRES] = 1/(b*math.sqrt(BINS))
    wrong = torch.zeros_like(expected)
    wrong[ii, ii % WIRES] = 1/math.sqrt(h)
    assert bins.shape == (h,BINS) and torch.equal(wires.argmax(1),expected.argmax(1))
    error = (wires.double()-expected).abs().max().item()
    assert error < 1e-8
    return dict(width=h, bin_width=b, impulses=h, coefficient=1/(b*math.sqrt(BINS)),
                raw_coordinate_1_actual_wire=wires[1].argmax().item(), raw_coordinate_1_v1_wire=1,
                max_fp32_impulse_error=error, old_formula_max_error=(wires-wrong).abs().max().item(),
                old_formula_wrong_wire_count=int((wrong.argmax(1)!=wires.argmax(1)).sum()))


def raw_rows(h, phase, generator):
    # Structured offsets give nonzero, unequal teacher and student relations.
    x = torch.randn(1,5,h, generator=generator)*.08
    for row in range(5):
        for col in range(h):
            q = (col//(h//BINS)) % WIRES
            x[0,row,col] += .8*math.sin(phase+.7*q+.6*row)+.13*row*math.cos(phase+.5*q)
    return x.requires_grad_()


def angles(raw, *, old=False):
    h = len(raw)
    b = h//BINS
    result = [0.]*WIRES
    for q in range(WIRES):
        positions = [i for i in range(h) if (i % WIRES if old else (i//b)%WIRES)==q]
        result[q] = math.fsum(raw[i] for i in positions)/(math.sqrt(h) if old else b*math.sqrt(BINS))
    return result


def oracle(rows,depth,old=False):
    angle_rows = [angles(x,old=old) for x in rows[:4]]
    circuits = [[a.copy() for _ in range(depth)] for a in angle_rows]
    values = [verify.fidelity(circuits[i],circuits[j]) for i,j in PAIRS]
    return values,circuits


def check_loss(hs,ht,win,train,depth,family):
    sraw = hs.detach()[0].tolist()
    traw = ht.detach()[0].tolist()
    sv, sc = oracle(sraw,depth)
    tv, _ = oracle(traw,depth)
    diff = [a-b for a,b in zip(sv,tv)]
    hand = WEIGHT*sum(v*v for v in diff)/(2*len(PAIRS))  # Fidelity residuals are within Huber delta=1.
    pooled_vjp = [[0.]*WIRES for _ in range(5)]
    for (i,j),resid in zip(PAIRS,diff):
        seed = WEIGHT*resid/len(PAIRS)
        for q in range(WIRES):
            pooled_vjp[i][q] += seed*verify.gate_shift(sc[i],sc[j],q)
            pooled_vjp[j][q] += seed*verify.gate_shift(sc[j],sc[i],q)
    h = hs.shape[-1]
    b = h//BINS
    expected = torch.tensor([[g[(i//b)%WIRES]/(b*math.sqrt(BINS)) for i in range(h)]
                             for g in pooled_vjp],dtype=torch.float64)
    trial = SimpleNamespace(family=family,scale=1.)
    terms,ids = train._semantic_terms(hs,ht,win,trial,{"n_qubits":WIRES},{"huber_delta":1.},{})
    loss = WEIGHT*terms["relation"]
    actual,teacher_vjp = torch.autograd.grad(loss,(hs,ht),allow_unused=True)
    assert ids["pairs"] == PAIRS and [k["offset"] for k in ids["keys"]]==[0,1,2,3]
    assert teacher_vjp is None and float(actual[0,4].abs().max())==0
    err = (actual[0].double()-expected).abs().max().item()
    reference_max = expected.abs().max().item()
    value_err = abs(float(loss.detach())-hand)
    assert hand>1e-5 and reference_max>1e-7 and value_err<5e-8 and err/reference_max<2e-5
    old_s,_ = oracle(sraw,depth,True)
    old_t,_ = oracle(traw,depth,True)
    old_loss = WEIGHT*sum((a-b)**2 for a,b in zip(old_s,old_t))/(2*len(PAIRS))
    assert abs(hand-old_loss)>1e-5
    return dict(depth=depth,family=family,weighted_native_huber=float(loss.detach()),weighted_formula_huber=hand,
                old_weighted_formula_huber=old_loss,abs_huber_error=value_err,student_raw_vjp_max_error=err,
                max_reference_raw_vjp=reference_max,relative_max_norm_error=err/reference_max,
                compared_student_coordinates=actual.numel(),teacher_detached=teacher_vjp is None,
                unselected_raw_coordinates_zero=h, ordered_pairs=ids["pairs"])


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    packed = subprocess.check_output(["git","archive","--format=zip",NATIVE,"src/qrkd"],cwd=ROOT)
    hashes = {}
    with tempfile.TemporaryDirectory(prefix="fixture-native-",dir=HERE) as tmp:
        with ZipFile(io.BytesIO(packed)) as archive:
            for path in archive.namelist():
                if path.startswith("src/qrkd/") and path.endswith(".py"):
                    archive.extract(path,tmp)
        sys.path.insert(0,str(Path(tmp)/"src"))
        feat = importlib.import_module("qrkd.features")
        rel = importlib.import_module("qrkd.comparative_relations")
        train = importlib.import_module("qrkd.comparative_language_train")
        lt = importlib.import_module("qrkd.language_training")
        for mod in (feat,rel,train,lt,train.baselines,rel.dense):
            file = Path(mod.__file__).resolve()
            relpath = file.relative_to(tmp).as_posix()
            content = file.read_bytes()
            assert content==subprocess.check_output(["git","show",NATIVE+":"+relpath],cwd=ROOT)
            hashes[relpath] = hashlib.sha256(content).hexdigest()
        impulses = [impulse(h,feat,rel) for h in (384,768)]
        gen = torch.Generator().manual_seed(37011)
        hs,ht = raw_rows(384,.31,gen),raw_rows(768,1.93,gen)
        win = lt.Window("synthetic",0,0,1,(1,3,4,8,11))
        gradients = [check_loss(hs,ht,win,train,d,f) for d,f in ((1,"trig_r1"),(2,"dense_fidelity_r2"))]
    return dict(native_commit=NATIVE,native_python_sha256=hashes,source="deterministic synthetic hidden rows and unit impulses",
                torch=str(torch.__version__),torch_threads=torch.get_num_threads(),impulse_checks=impulses,
                weighted_gradient_checks=gradients,real_data_access=0,model_fits=0,qpu_calls=0)


if __name__=="__main__":
    print(json.dumps(main(),indent=2,sort_keys=True))
