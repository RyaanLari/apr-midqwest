"""Audit semantic pairing by independent coordinate tags and analytic pullbacks."""
import json
import subprocess
import sys
import types

import torch

REF="83dc34e9f2147e188299ad0fb2aa787216884b8a"
torch.set_num_threads(1)
torch.set_num_interop_threads(1)


def audit(f):
    teacher_phys=[(b,t,c) for b in range(4) for t in range(512) for c in range(24)]
    student_phys=[(b,t,c) for b in range(4) for t in range(512) for c in range(12)]
    matches=[]
    for i,(a,b) in enumerate(zip(teacher_phys,student_phys)):
        assert f.decode_flat32(i,4,512,768)==a and f.decode_flat32(i,4,512,384)==b
        if a==b: matches.append(i)
    assert matches==list(range(12))
    keys=[f.TokenKey("window-"+str(i),"doc",17,9) for i in range(3)]
    # Distinct windows intentionally share document, offset and token ID.
    s=torch.arange(4*128,dtype=torch.float64).reshape(1,4,128).requires_grad_()
    t=torch.arange(4*256,dtype=torch.float64).reshape(1,4,256).requires_grad_()
    sm=[[keys[1],None,keys[2],keys[0]]]
    tm=[[keys[0],keys[2],None,keys[1]]]
    blocks={}
    for bands in (1,2):
        a=f.token_features(t,tm,layer="teacher-final",bands=bands)
        b=f.token_features(s,sm,layer="student-final",bands=bands)
        selected=[(0,2*bands),(2*bands,2*bands),(0,2*bands)]
        semantic=f.indexed_pairs(a.keys,selected)
        paired=f.pair_features(a,b,semantic)
        expected_s=torch.zeros_like(s)
        weight=torch.tensor([[1.,-0.5],[0.25,-1.25],[2.,0.125]],dtype=torch.float64)
        loss=(paired.student[...,31]*weight).sum()
        assert not paired.teacher.requires_grad
        grad,=torch.autograd.grad(loss,s)
        for i,tuple_pair in enumerate(selected):
            for j,k in enumerate(tuple_pair):
                token_number,band=divmod(k,bands)
                token=[keys[0],keys[2],keys[1]][token_number]
                ps=sm[0].index(token)
                pt=tm[0].index(token)
                for bank,physical,frame,width in ((paired.student,ps,s,128),(paired.teacher,pt,t,256)):
                    size=width//(32*bands)
                    start=band*(width//bands)+31*size
                    assert bank[i,j,31].item()==frame[0,physical,start:start+size].mean().item()
                size=128//(32*bands)
                start=band*(128//bands)+31*size
                expected_s[0,ps,start:start+size]+=weight[i,j]/size
        assert torch.equal(grad,expected_s)
        blocks[bands]=float((grad-expected_s).abs().max())
    changed=f.token_features(s,[[keys[1],None,keys[2],f.TokenKey("bad","doc",17,9)]],layer="student-final",bands=2)
    try: f.pair_features(a,changed,semantic)
    except ValueError: pass
    else: raise AssertionError("Mismatched window key entered the same pair")
    ids=[f.ImageKey(str(i),"crop1") for i in range(3)]
    teacher=torch.arange(3*2*4,dtype=torch.float64).reshape(3,2,2,2).requires_grad_()
    student=torch.arange(3*3*4,dtype=torch.float64).reshape(3,3,2,2).requires_grad_()
    for spatial in (False,True):
        groups=[ids[:2],ids[2:]]
        tb=f.image_features(teacher,ids,groups,layer="T",grid_id="registered",spatial=spatial)
        sb=f.image_features(student,[ids[2],ids[0],ids[1]],groups[::-1],layer="S",grid_id="registered",spatial=spatial)
        # The CHW flatten entry at y=1,x=0 corresponds to offset 2 in channel 0.
        index=2 if spatial else 0
        pair=f.pair_features(tb,sb,f.indexed_pairs(tb.keys,[(index,index)]))
        entry=0 if spatial else 2
        grad,=torch.autograd.grad(pair.student[0,:,entry].sum(),student)
        desired=torch.zeros_like(student)
        desired[1:,0,1,0]=1.
        assert torch.equal(grad,desired) and not pair.teacher.requires_grad
    return {"physical_rows_compared":len(student_phys),"matching_rows":matches,
            "token_and_relative_band_vjp_abs_errors":blocks,"vision_chw_and_spatial_pullbacks_exact":True,
            "incorrect_window_rejected":True,"torch":torch.__version__}


if __name__=="__main__":
    module=types.ModuleType("reviewed_features")
    sys.modules[module.__name__]=module
    src=subprocess.check_output(["git","show",REF+":src/qrkd/features.py"])
    exec(compile(src,REF+":src/qrkd/features.py","exec"),module.__dict__)
    print(json.dumps(audit(module),indent=2))
