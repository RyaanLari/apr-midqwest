"""Independent EVAL-001 mutation checks against the evaluator and weight-level paths."""
import math
import unittest
from importlib.util import find_spec

from qrkd import language_eval as le


DOCS = {"A":[0,2,1,3,0,1], "B":[2,0,4], "C":[3,1]}
# Hand enumerated from the three documents, without using plan ownership or the scorer.
TARGETS = [(d,i) for d,seq in DOCS.items() for i in range(1,len(seq))]
NUMERATORS = [3,9,4,1,2,1,12,2]
EXPECTED = dict(zip(TARGETS,[math.log(22/k) for k in NUMERATORS],strict=True))


def language_plan(pack):
    docs=[le.SourceDocument(k,"group-"+k,"validation",k) for k in DOCS]
    corpus=le.audit_corpus("synthetic-EVAL-001","v1",docs)
    tokenizer=le.TokenizerIdentity("integer-test","v1",5,(("fixture","0"*64),),pad_id=0)
    return le.make_plan(corpus,"validation",tokenizer,DOCS,context_tokens=3,stride=2,row_tokens=8,pack=pack)


def score_mutant(plan, fault=None):
    all_rows=[]
    for row in plan.rows:
        mask=row.attention_allowed()
        logits=[]
        for q in range(len(row.input_ids)):
            prefix=[v for j,v in enumerate(row.input_ids)
                    if (j<=q if fault=="global_attention" else mask[q][j])]
            favored=(sum((k+1)*v for k,v in enumerate(prefix))+len(prefix))%5
            logits.append([math.log(j+1+7*(j==favored)) for j in range(5)])
        if fault=="current_token_logit":
            logits=logits[1:]+[logits[-1]]
        losses=le.score_row(row,logits,5)
        if fault=="ignore_pad_token_id":
            losses=[x for x in losses if DOCS[x.key[0]][x.key[1]]!=0]
        all_rows.extend(losses)
    return all_rows


class LanguageFaults(unittest.TestCase):
    observations={}

    def test_hand_targets_and_faults(self):
        plan=language_plan(True)
        reference=math.fsum(EXPECTED.values())
        expected_ppl=22/math.prod(NUMERATORS)**(1/8)
        clean=score_mutant(plan)
        for mode in [False,True]:
            rows=score_mutant(language_plan(mode))
            self.assertEqual([x.key for x in rows],TARGETS)
            for loss in rows:
                self.assertAlmostEqual(loss.nll,EXPECTED[loss.key],delta=1e-12)
            summary=le.summarize([rows],TARGETS)
            self.assertEqual(summary.valid_tokens,8)
            self.assertAlmostEqual(summary.total_nll,reference,delta=1e-12)
            self.assertAlmostEqual(summary.perplexity,expected_ppl,delta=1e-12)
        self.assertEqual(plan.rows[1].position_ids,(0,1,2,0,1,2,0,1))
        errors={}
        for f in ["current_token_logit","global_attention"]:
            failures=[(x.key,abs(x.nll-EXPECTED[x.key])) for x in score_mutant(plan,f)]
            errors[f]=max(diff for _,diff in failures)
            self.assertGreater(errors[f],1e-3)
            if f=="global_attention":
                self.assertTrue(any(k[0] in ("B","C") and diff>1e-3 for k,diff in failures))
        groups=[[x.nll for x in clean if x.key[0]==d] for d in DOCS]
        means=[sum(group)/len(group) for group in groups]
        wrong_batch_ppl=math.exp(sum(means)/len(means))
        wrong_macro_ppl=sum(math.exp(x) for x in means)/len(means)
        self.assertGreater(abs(wrong_batch_ppl-expected_ppl),.01)
        self.assertGreater(abs(wrong_macro_ppl-expected_ppl),.01)
        invalid={"drop_valid_pad_id":score_mutant(plan,"ignore_pad_token_id"),
                 "score_padded_position":clean+[le.TokenLoss(("padding",0),math.log(5))],
                 "rescore_overlap_context":clean+[le.TokenLoss(("A",4),EXPECTED[("A",4)])],
                 "miss_tail":clean[:-1]}
        for name,malformed in invalid.items():
            with self.subTest(name=name), self.assertRaises(ValueError):
                le.summarize([malformed],TARGETS)
        self.observations.update(targets=[[d,i,EXPECTED[(d,i)]] for d,i in TARGETS],
            total_nll=reference,valid_tokens=8,ppl=expected_ppl,
            max_token_nll_mutations=errors,rejected_coverage_mutations=list(invalid),
            unweighted_document_average_ppl=wrong_batch_ppl,mean_of_document_ppl=wrong_macro_ppl)

    def test_split_contamination(self):
        one=le.SourceDocument("a","g","train","café\nx")
        dup=le.SourceDocument("b","other","validation","cafe\u0301\r\nx")
        with self.assertRaises(ValueError):
            le.audit_corpus("fixture","v1",[one,dup])
        with self.assertRaises(ValueError):
            le.audit_corpus("fixture","v1",[one,le.SourceDocument("c","g","validation","new")])
        audit=le.audit_corpus("fixture","v1",[one,le.SourceDocument("b","other","train",dup.text)])
        self.assertEqual(audit.duplicate_to_retained,(("b","a"),))
        self.observations["split_faults"]=["normalized_cross_split_duplicate","shared_source_group"]


if find_spec("torch") is not None:
    import numpy as np
    import torch
    from qrkd import baselines as bl, dense
    from qrkd.features import FeatureBank, TokenKey, indexed_pairs, pair_features


def fixture():
    x=np.array([[.7,-.3],[1.1,.4],[-.9,.6],[.25,1.3]])
    w=np.array([[.34,-.71,.11,.45],[-.46,.18,.79,-.22]])
    t=np.array([[.74,.28,-.39,.17],[.41,-.83,.31,.65]])
    pairs=np.array([[0,2],[2,1],[1,3],[0,2],[3,0]])
    triples=np.array([[0,2,1],[2,1,3],[1,3,0],[0,2,1]])
    return x,w,t,pairs,triples


def state(row,r):
    # Independent basis transition matrix on wires (0=MSB,1=LSB).
    chain=np.eye(4)[[0,1,3,2]]
    ident=np.eye(2)
    out=np.array([1.,0.,0.,0.])
    for _ in range(r):
        for j,value in enumerate(row):
            c,s=math.cos(value/2),math.sin(value/2)
            rot=np.array([[c,-s],[s,c]])
            out=(np.kron(rot,ident) if j%2==0 else np.kron(ident,rot)) @ out
        out=chain @ out
    return out


def reference_features(h,pairs,name):
    i,j=pairs.T
    if name in ("fid1","fid2","hs1"):
        u=np.array([state(v,2 if name=="fid2" else 1) for v in h])
        if name=="hs1":
            rhos=[a.reshape(2,2)@a.reshape(2,2).T for a in u]
            return np.array([np.trace(rhos[a]@rhos[b]) for a,b in pairs])
        return np.array([np.dot(u[a],u[b])**2 for a,b in pairs])
    dots=(h@h.T)
    if name=="linear":
        return dots[i,j]
    if name=="gram_row":
        return (dots/np.linalg.norm(dots,axis=1,keepdims=True))[i,j]
    if name=="cosine":
        return dots[i,j]/(np.linalg.norm(h[i],axis=1)*np.linalg.norm(h[j],axis=1))
    if name=="rbf":
        return np.exp(-.6*np.sum((h[i]-h[j])**2,axis=1))
    if name=="polynomial":
        return (.6*dots[i,j]+.4)**2
    if name=="trig_r1":
        return reference_features(h,pairs,"fid1")
    if name=="rkd_distance":
        length=np.linalg.norm(h[i]-h[j],axis=1)
        return length/length.mean()
    raise ValueError(name)


def scalar_loss(w,t,name):
    x,_,_,pairs,tri=fixture()
    h,teacher=x@w,x@t
    if name=="rkd_angle":
        def angle(v):
            a=v[tri[:,0]]-v[tri[:,1]]
            b=v[tri[:,2]]-v[tri[:,1]]
            return np.sum(a*b,axis=1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))
        delta=angle(h)-angle(teacher)
    elif name=="task" or name=="output_kd":
        temp=1.7 if name=="output_kd" else 1.
        def probabilities(v):
            e=np.exp(v/temp)
            return e/e.sum(axis=1,keepdims=True)
        p=probabilities(h)
        if name=="task":
            return -np.log(p[np.arange(4),[1,3,0,2]]).mean()
        q=probabilities(teacher)
        return temp**2*np.sum(q*np.log(q/p),axis=1).mean()
    else:
        delta=reference_features(h,pairs,name)-reference_features(teacher,pairs,name)
    return np.where(abs(delta)<=1,delta**2/2,abs(delta)-.5).mean()


def expected_grad(w,t,name):
    g=np.zeros_like(w)
    for ij in np.ndindex(w.shape):
        unit=np.zeros_like(w)
        unit[ij]=1e-5
        g[ij]=(scalar_loss(w+unit,t,name)-scalar_loss(w-unit,t,name))/2e-5
    return g


def torch_loss(w,t,name,fault=None):
    x,_,_,pairs,tri=fixture()
    x=torch.from_numpy(x)
    if name not in ("fid1","fid2","hs1"):
        h,teach=x@w,x@t
        p=torch.from_numpy(pairs).long()
        if name=="rkd_distance":
            return bl.rkd_distance(h,teach,p)
        if name=="rkd_angle":
            return bl.rkd_angle(h,teach,torch.from_numpy(tri).long())
        if name=="output_kd":
            return bl.output_kd(h,teach,temperature=1.7)
        if name=="task":
            return bl.task_cross_entropy(h,torch.tensor([1,3,0,2]))
        opt=bl.KernelSpec(name,gamma=.6,offset=.4,n_qubits=2)
        return bl.kernel_loss(h,teach,p,opt)
    keys=[TokenKey("fixture","doc",i,9+i) for i in range(4)]
    sorder,torder=[1,3,0,2],[2,0,3,1]
    def bank(m,order,layer):
        feat=(x@m)[order]
        return FeatureBank(feat,tuple(keys[i] for i in order),"native_fixture",layer,tuple(feat.shape),())
    sb,tb=bank(w,sorder,"student"),bank(t,torder,"teacher")
    q=pair_features(tb,sb,indexed_pairs(keys,pairs.tolist()))
    spec=dense.KernelSpec(2,2 if name=="fid2" else 1,"first_wire_hs" if name=="hs1" else "fidelity")
    sv=dense.pair_values(sb.values,q.student_indices,spec).values
    if fault=="detached":
        sv=sv.detach()+0*w.sum()
    elif fault=="wrong_vjp":
        sv=sv.detach()+.25*(sv-sv.detach())
    tv=dense.pair_values(tb.values,q.student_indices if fault=="misindexed" else q.teacher_indices,spec).values
    if fault=="teacher_leak":
        return ((sv-tv)**2).mean()/2
    return bl.relation_loss(sv,tv)


@unittest.skipUnless(find_spec("torch") is not None,"optional CPU PyTorch required")
class GradientFaults(unittest.TestCase):
    observations={}

    def test_weight_liveness_derivative_and_step(self):
        _,weights,teacher,_,_=fixture()
        names=["fid1","fid2","hs1","linear","gram_row","cosine","rbf","polynomial","trig_r1",
               "rkd_distance","rkd_angle","task","output_kd"]
        for name in names:
            with self.subTest(name=name):
                w=torch.tensor(weights,requires_grad=True)
                t=torch.tensor(teacher,requires_grad=True)
                loss=torch_loss(w,t,name)
                ref=scalar_loss(weights,teacher,name)
                g=expected_grad(weights,teacher,name)
                grad,tg=torch.autograd.grad(loss,(w,t),allow_unused=True)
                self.assertIsNone(tg)
                self.assertGreater(np.linalg.norm(g),1e-6)
                forward=abs(loss.item()-ref)
                vjp=np.max(abs(grad.numpy()-g))
                self.assertLessEqual(forward,1e-11)
                self.assertLessEqual(vjp,2e-8)
                actual=[]
                for coeff in (0.,.31):
                    p=torch.nn.Parameter(torch.tensor(weights))
                    teach=torch.nn.Parameter(torch.tensor(teacher))
                    opt=torch.optim.SGD([p],lr=.07)
                    obj=.02*p.square().sum()+coeff*torch_loss(p,teach,name)
                    obj.backward()
                    opt.step()
                    self.assertIsNone(teach.grad)
                    self.assertTrue(np.array_equal(teach.detach().numpy(),teacher))
                    actual.append(p.detach().numpy().copy())
                step_error=np.max(abs(actual[1]-actual[0]+.07*.31*g))
                self.assertLessEqual(step_error,2e-9)
                self.observations[name]=dict(loss=ref,grad_norm=np.linalg.norm(g),value_error=forward,
                    max_weight_grad_error=vjp,max_step_delta_error=step_error,teacher_detached=True)

    def test_incorrect_gradients_and_indices_are_detected(self):
        _,weights,teacher,_,_=fixture()
        errors={}
        for name in ["fid1","fid2","hs1"]:
            g=expected_grad(weights,teacher,name)
            rows={}
            for fault in ["detached","wrong_vjp","misindexed","teacher_leak"]:
                w=torch.tensor(weights,requires_grad=True)
                t=torch.tensor(teacher,requires_grad=True)
                obj=torch_loss(w,t,name,fault)
                sw,tw=torch.autograd.grad(obj,(w,t),allow_unused=True)
                discrepancy=float(np.max(abs(sw.numpy()-g)))
                if fault=="teacher_leak":
                    self.assertGreater(tw.norm().item(),1e-6)
                    rows[fault]=tw.norm().item()
                else:
                    self.assertIsNone(tw)
                    self.assertGreater(discrepancy,1e-6)
                    if fault!="misindexed":
                        self.assertAlmostEqual(obj.item(),scalar_loss(weights,teacher,name),delta=1e-11)
                    else:
                        self.assertGreater(abs(obj.item()-scalar_loss(weights,teacher,name)),1e-6)
                    rows[fault]=discrepancy
            errors[name]=rows
        self.observations["fault_witnesses"]=errors
