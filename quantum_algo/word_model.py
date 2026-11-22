"""Matrix-free 8-qubit word Quixer; no ancillary registers."""
import math
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

VARIANTS=('ry_crx','ry_crz','ry_mixed')
class WordQuixer(nn.Module):
 def __init__(self,variant='ry_crx',seed=42,qubits=8,vocab=8192,context=3,coefficients=(.025,.35,.30,.025,.30),final_ry=True):
  super().__init__()
  if variant not in VARIANTS:raise ValueError(variant)
  torch.manual_seed(seed);self.variant=variant;self.qubits=qubits;self.context=context;self.final_ry=final_ry
  self.embedding=nn.Embedding(vocab,32);self.projection=nn.Linear(32,(5 if final_ry else 4)*qubits,bias=False)
  self.magnitudes=nn.Parameter(torch.arange(context)*.1);self.phases=nn.Parameter(torch.zeros(context))
  self.coefficients=nn.Parameter(torch.tensor(coefficients,dtype=torch.float32))
  self.ff_angles=nn.Parameter(torch.randn(3*qubits,generator=torch.Generator().manual_seed(seed+10000))*.1)
  self.head=nn.Sequential(nn.Linear(3*qubits,32),nn.ReLU(),nn.Linear(32,vocab))
  nn.init.orthogonal_(self.projection.weight,gain=math.sqrt(1/3),generator=torch.Generator().manual_seed(seed+20000))
  ids=torch.arange(2**qubits);self.register_buffer('ids',ids)
  self.register_buffer('flips',torch.stack([ids^(1<<q) for q in range(qubits)]))
  self.register_buffer('signs',torch.stack([1-2*((ids>>q)&1) for q in range(qubits)]))
 def gate(self,state,angle,target,axis,control=None):
  a=angle[...,None]/2;sign=self.signs[target];flipped=state[...,self.flips[target]]
  if axis=='x':rot=a.cos()*state-1j*a.sin()*flipped
  elif axis=='y':rot=a.cos()*state-a.sin()*sign*flipped
  else:rot=torch.exp(-1j*a*sign)*state
  if control is not None:rot=torch.where(((self.ids>>control)&1).bool(),rot,state)
  return rot
 def token_circuit(self,state,angles):
  k=0
  for sweep in range(2):
   for q in range(self.qubits):state=self.gate(state,angles[...,k],q,'y');k+=1
   axis='x' if self.variant=='ry_crx' or (self.variant=='ry_mixed' and sweep==0) else 'z'
   for q in range(self.qubits):state=self.gate(state,angles[...,k],(q+1)%self.qubits,axis,q);k+=1
  if self.final_ry:
   for q in range(self.qubits):state=self.gate(state,angles[...,k],q,'y');k+=1
  return state
 def mix(self,state,angles):
  expanded=state[:,None,:].expand(-1,self.context,-1)
  if self.training and torch.is_grad_enabled():out=checkpoint(self.token_circuit,expanded,angles,use_reentrant=False)
  else:out=self.token_circuit(expanded,angles)
  b=self.magnitudes.softmax(0)*torch.exp(1j*self.phases)
  return torch.einsum('l,bln->bn',b,out)
 def features(self,tokens):
  if tokens.ndim!=2 or tokens.shape[1]!=self.context:raise ValueError(f"Expected [batch, {self.context}] token IDs")
  angles=self.projection(self.embedding(tokens));v=torch.zeros(tokens.shape[0],2**self.qubits,dtype=torch.complex64,device=tokens.device);v[:,0]=1
  term=v;total=self.coefficients[0]*v
  for degree in range(1,len(self.coefficients)):
   term=self.mix(term,angles);total=total+self.coefficients[degree]*term
  norm=torch.linalg.vector_norm(total,dim=-1,keepdim=True)
  if (norm<1e-10).any():raise FloatingPointError('Zero polynomial state')
  state=total/norm
  for q in range(self.qubits):
   for j,axis in enumerate('yzy'):state=self.gate(state,self.ff_angles[3*q+j],q,axis)
  features=[]
  for q in range(self.qubits):
   cross=state.conj()*state[:,self.flips[q]]
   features.extend([cross.sum(-1).real,(-1j*self.signs[q]*cross).sum(-1).real,(state.abs().square()*self.signs[q]).sum(-1)])
  return torch.stack(features,-1)
 def forward(self,tokens):return self.head(self.features(tokens))
 def qiskit_token(self,angles):
  from qiskit import QuantumCircuit
  qc=QuantumCircuit(self.qubits);k=0
  for sweep in range(2):
   for q in range(self.qubits):qc.ry(float(angles[k]),q);k+=1
   axis='crx' if self.variant=='ry_crx' or (self.variant=='ry_mixed' and sweep==0) else 'crz'
   for q in range(self.qubits):getattr(qc,axis)(float(angles[k]),q,(q+1)%self.qubits);k+=1
  if self.final_ry:
   for q in range(self.qubits):qc.ry(float(angles[k]),q);k+=1
  return qc
