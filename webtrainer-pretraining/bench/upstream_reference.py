"""Reference-only execution of exact upstream NTXEnt source against native exported vectors.
Not a dependency or Python wrapper of the Rust production candidate. Supply local upstream
source files at pinned 24c10f0 and Torch 2.13.0+cpu; source Git hashes are mandatory.
"""
import ast
import hashlib
import os
import pathlib
import statistics
import sys
import time
from typing import Optional
import torch
import torch.nn.functional as F
import torch.distributed as dist

assert torch.__version__ == '2.13.0+cpu'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
for key in ('RANK','LOCAL_RANK','SLURM_PROCID','JSM_NAMESPACE_RANK'):
    os.environ.pop(key,None)

def load(path, expected):
    b=pathlib.Path(path).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==expected
    return ast.parse(b, filename=str(path))

def run_exact(source, names, path):
    nodes=[n for n in source.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names or isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
    assert len(nodes)==len(names), [getattr(n,'name',None) for n in nodes]
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(path),'exec'),globals())

distributed,losses,receipt,reps=sys.argv[1:];reps=int(reps)
run_exact(load(distributed,'ff3e48bad7853919e4dc2aeea2c12b7db3e98f96'),{'_RANK_ENV_KEYS','is_dist_avail_and_initialized','get_rank','get_world_size','all_gather'},distributed)
run_exact(load(losses,'0327fd6338a7de299da4e315219b12ff6ddb5537'),{'InfoNCELoss','_gather_paired_views','NTXEntLoss'},losses)
f=pathlib.Path(receipt).read_text().splitlines();b,d,actual=f[0].split('\t');b,d,actual=int(b),int(d),float(actual)
rows=[tuple(map(int,x.split('\t'))) for x in f[1:]];assert len(rows)==2*b*d
z=torch.tensor([x/2**32 for x,_ in rows],dtype=torch.float64).reshape(2*b,d)
g=torch.tensor([x/2**32 for _,x in rows],dtype=torch.float64).reshape(2*b,d)
loss=NTXEntLoss(temperature=0.5);p=z.clone().requires_grad_(True);v=loss(p[:b],p[b:]);v.backward()
loss_error=abs(v.item()-actual);grad_error=(p.grad-g).abs().max().item()
assert loss_error<1e-8 and grad_error<1e-7,(loss_error,grad_error)
print(f'batch={b} dim={d} upstream_loss={v.item():.12f} loss_abs={loss_error:.3e} gradient_max_abs={grad_error:.3e}')
for dtype in (torch.float64,torch.float32):
    inp=z.to(dtype)
    for _ in range(5):
        p=inp.clone().requires_grad_(True);loss(p[:b],p[b:]).backward()
    times=[]
    for _ in range(reps):
        t=time.perf_counter_ns();p=inp.clone().requires_grad_(True);loss(p[:b],p[b:]).backward();times.append((time.perf_counter_ns()-t)/1e6)
    print(f'upstream_torch={torch.__version__} dtype={dtype} reps={reps} median_ms={statistics.median(times):.6f}')
