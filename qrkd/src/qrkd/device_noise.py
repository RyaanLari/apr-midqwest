"""Deterministically compile registered four-wire return/basis circuits and evaluate local noise."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations
import math

import numpy as np
from qiskit import QuantumCircuit, transpile
from qiskit.circuit import ParameterVector
from qiskit.transpiler import CouplingMap


N=4
METHODS={"S01-R1":(1,"ry","open","return"),"S02-R2":(2,"ry","open","return"),
         "EXT-YZ2-F-v1":(2,"yz","open","return"),"EXT-YZ2-STAR-F-v1":(2,"yz","star","return"),
         "EXT-YZ2-HS1ZZ-v1":(2,"yz","open","projected")}
SCENARIOS={"ideal":(0.,0.,0.),"readout":(0.,0.,.04),"moderate":(.0004,.006,.01),"stress":(.002,.035,.04)}


def angles(raw,method):
    x=np.asarray(raw)
    if METHODS[method][1]=="ry":
        return x[:N]+x[N:], np.tile(np.eye(N),(1,2))
    scale=np.sqrt(1+np.mean(x*x))
    t=np.tanh(x/scale)
    jac=(math.pi/2)*(1-t*t)[:,None]*(np.eye(2*N)/scale-np.outer(x,x)/(2*N*scale**3))
    return math.pi/2*t,jac


def flat_slots(raw, method):
    a,jac=angles(raw,method)
    reps=METHODS[method][0]
    return np.tile(a,reps), np.tile(jac,(reps,1))


def branch(method,params,*,omit_final):
    reps,axis,topology,_=METHODS[method]
    reg=QuantumCircuit(N)
    k=N if axis=="ry" else 2*N
    for r in range(reps):
        for q in range(N):
            reg.ry(params[r*k+q],q)
            if axis=="yz":
                reg.rz(params[r*k+N+q],q)
        if not (omit_final and r==reps-1):
            for q in range(1,N):
                reg.cx(q-1 if topology=="open" else 0,q)
    return reg


def logical(method,basis):
    r,axis,_,read=METHODS[method]
    size=r*(N if axis=="ry" else 2*N)
    v=ParameterVector("z",size*(2 if read=="return" else 1))
    circuit=QuantumCircuit(N,N)
    circuit.compose(branch(method,v[:size],omit_final=read=="return"),inplace=True)
    if read=="return":
        circuit.compose(branch(method,v[size:],omit_final=True).inverse(),inplace=True)
    elif basis in ("X","Y"):
        for q in range(N):
            if basis=="Y":
                circuit.sdg(q)
            circuit.h(q)
    circuit.measure(range(N),range(N))
    return circuit, list(v)


def compiler(method,layout,basis):
    circuit,param=logical(method,basis)
    edges=list(permutations(range(N),2)) if layout=="complete" else [(a,b) for a,b in permutations(range(N),2) if abs(a-b)==1]
    q=transpile(circuit,basis_gates=["rz","sx","x","cx"],coupling_map=CouplingMap(edges),
                initial_layout=list(range(N)),routing_method="basic",optimization_level=0,seed_transpiler=732061)
    ops=[]
    outmap={}
    cxlevels=[0]*N
    opcounts={}
    for gate in q.data:
        name=gate.operation.name
        wires=tuple(q.find_bit(bit).index for bit in gate.qubits)
        opcounts[name]=opcounts.get(name,0)+1
        if name=="measure":
            outmap[q.find_bit(gate.clbits[0]).index]=wires[0]
            continue
        if name=="cx":
            a,b=wires
            cxlevels[a]=cxlevels[b]=1+max(cxlevels[a],cxlevels[b])
        if name=="rz":
            value=gate.operation.params[0]
            deps=getattr(value,"parameters",set())
            zero=float(value.bind({p:0. for p in deps})) if deps else float(value)
            coeff=[(param.index(p),float(value.gradient(p))) for p in deps]
        else:
            zero,coeff=0.,[]
        ops.append((name,wires,zero,coeff))
    if set(outmap)!=set(range(N)) or set(outmap.values())!=set(range(N)):
        raise ValueError("Incomplete final measurement layout")
    routing=np.array([sum(((i>>q)&1)<<p for q,p in outmap.items()) for i in range(2**N)])
    return ops, routing, {"basis":basis,"depth_native_excluding_measure":q.depth(lambda inst:inst.operation.name!="measure"),
                           "depth_cx":max(cxlevels),"counts":opcounts,"logical_to_final_physical":outmap,
                           "parameter_occurrences":len(param),"compiled_affine_rz_terms":sum(len(c) for _,_,_,c in ops)}


@lru_cache(None)
def locations(wires,n):
    env=[q for q in range(n) if q not in wires]
    expand=lambda i,sites:sum(((i>>k)&1)<<q for k,q in enumerate(sites))
    return np.array([[expand(e,env)|expand(s,wires) for s in range(2**len(wires))] for e in range(2**len(env))])


def replacement(rho,wires,n):
    ix=locations(tuple(wires),n)
    marginal=sum(rho[...,ix[:,k,None],ix[None,:,k]] for k in range(ix.shape[1]))/ix.shape[1]
    out=np.zeros_like(rho)
    for k in range(ix.shape[1]):
        out[...,ix[:,k,None],ix[None,:,k]]=marginal
    return out


@lru_cache(None)
def fixed_gate(name,wires):
    ids=np.arange(2**N)
    if name=="cx":
        a,b=wires
        return np.eye(2**N)[ids^(((ids>>a)&1)<<b)]
    q=wires[0]
    x=np.eye(2**N)[ids^(1<<q)]
    if name=="x":
        return x
    if name=="sx":
        return .5*((1+1j)*np.eye(2**N)+(1-1j)*x)
    raise ValueError(name)


@lru_cache(None)
def mixer(e,n):
    b=np.array([[1-e,e],[e,1-e]])
    result=np.array([[1.]])
    for _ in range(n):
        result=np.kron(b,result)
    return result


def simulate(compilation,values):
    ops, routing, receipt=compilation
    state=np.eye(2**N,dtype=complex)[:,0]
    rho=np.stack([np.outer(state,state.conj())]*2)
    noisy=("moderate","stress")
    for name,wires,zero,coeff in ops:
        if name=="rz":
            ang=zero+sum(coef*values[k] for k,coef in coeff)
            phase=np.exp(.5j*ang*(2*((np.arange(2**N)>>wires[0])&1)-1))
            state=phase*state
            rho=(phase[:,None]*phase[None,:].conj())*rho
            continue
        u=fixed_gate(name,wires)
        state=u@state
        rho=u@rho@u.conj().T
        p=np.array([SCENARIOS[s][(name=="cx")*1] for s in noisy])[:,None,None]
        rho=(1-p)*rho+p*replacement(rho,wires,N)
    clean=(abs(state)**2)[routing]
    clean=clean/clean.sum()
    joint=np.stack([np.diag(x).real[routing] for x in rho])
    if np.min(joint)<-1e-10 or np.max(abs(joint.sum(1)-1))>1e-9:
        raise ValueError("Invalid density-matrix probabilities")
    result={}
    for name,(p1,p2,e) in SCENARIOS.items():
        survival=gate_survival(receipt,p1,p2)
        local=clean if name not in noisy else joint[noisy.index(name)]
        result[(name,"local")]=local@mixer(e,N)
        result[(name,"classical")]=(survival*clean+(1-survival)/2**N)@mixer(e,N)
    return {k:np.maximum(v,0)/np.maximum(v,0).sum() for k,v in result.items()}


def gate_survival(receipt,p1,p2):
    counts=receipt["counts"]
    return (1-p1)**(counts.get("sx",0)+counts.get("x",0))*(1-p2)**counts.get("cx",0)


def witness():
    maximum=0.
    for theta in (0.,.31,1.2,math.pi):
        s=np.array([np.cos(theta/2),np.sin(theta/2)])
        rho=np.outer(s,s)
        for p in (0.,.033,.4):
            for e in (0.,.07):
                dist=np.diag((1-p)*rho+p*replacement(rho,(0,),1))@mixer(e,1)
                ref=(1+(1-p)*(1-2*e)*math.cos(theta))/2
                maximum=max(maximum,abs(dist[0]-ref))
    b=np.array([1,0,0,1])/np.sqrt(2)
    bell=np.outer(b,b)
    p=.16
    result=(1-p)*bell+p*replacement(bell,(0,1),2)
    bellerr=abs(result[0,0] - ((1-p)/2+p/4))
    random=np.random.default_rng(123).normal(size=(4,4))+1j*np.random.default_rng(456).normal(size=(4,4))
    x=random@random.conj().T
    x/=np.trace(x)
    pauli=(np.eye(2),np.array([[0,1],[1,0]]),np.array([[0,-1j],[1j,0]]),np.diag([1,-1]))
    operations=[np.kron(np.eye(2),p0) for p0 in pauli]
    twirl=sum(m@x@m.conj().T for m in operations)/4
    twirlerr=np.max(abs(twirl-replacement(x,(0,),2)))
    assert max(maximum,bellerr,twirlerr)<1e-12
    return {"one_qubit_readout_probability_abs_error":float(maximum),"bell_p00":float(result[0,0]),
            "bell_abs_error":float(bellerr),"one_site_pauli_twirl_abs_error":float(twirlerr)}
