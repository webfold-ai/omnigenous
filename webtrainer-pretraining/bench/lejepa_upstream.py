"""Exact upstream LeJEPA numerical reference with externally supplied direction axes.
This explicitly substitutes ONLY direction sampling, NOT the reference objective or EP statistic.
Native direction RNG is not PyTorch RNG; this reference tests matching inputs, single CPU process.
"""
import ast, hashlib, pathlib, sys, statistics, time, os
from functools import cache
from importlib.util import find_spec
from types import SimpleNamespace
import torch
import torch.nn as nn
from torch.distributed import ReduceOp
assert torch.__version__ == '2.13.0+cpu'
torch.set_num_threads(1)
torch.set_num_interop_threads(1)
torch.set_default_dtype(torch.float64)
distributed=SimpleNamespace(all_reduce=lambda x,op:x,get_world_size=lambda:1)
def load(path,sha,names):
    b=pathlib.Path(path).read_bytes()
    assert hashlib.sha1(b'blob '+str(len(b)).encode()+b'\0'+b).hexdigest()==sha
    parsed=ast.parse(b,filename=path)
    nodes=[n for n in parsed.body if isinstance(n,(ast.ClassDef,ast.FunctionDef)) and n.name in names]
    assert len(nodes)==len(names)
    exec(compile(ast.Module(body=nodes,type_ignores=[]),path,'exec'),globals())
forward,modules,receipt,reps=sys.argv[1:5];reps=int(reps)
compare_paper=sys.argv[5:]==["--opposed-views"]
assert not sys.argv[5:] or compare_paper
load(modules,'bccaa6459e48841da859e0c11e4eaeede951ea0e',{'EppsPulley'})
SlicedEppsPulley=nn.Module # type annotation only; direction sampling deliberately fixed
load(forward,'65760d131076403b3f6ab81e13e64ea9c8df6fd8',{'_lejepa_loss'})
rows=pathlib.Path(receipt).read_text().splitlines();v,b,d,g,s=map(int,rows[0].split('\t')[:5]);native=list(map(float,rows[0].split('\t')[5:]))
n=v*b*d;zgrad=[tuple(map(int,line.split('\t'))) for line in rows[1:n+1]]
z=torch.tensor([x/2**32 for x,_ in zgrad]).reshape(v,b,d)
grad=torch.tensor([x/2**32 for _,x in zgrad]).reshape(v,b,d)
axes=torch.tensor([int(x)/2**32 for x in rows[n+1:]]).reshape(s,d).T.contiguous()
ep=EppsPulley(t_max=3.0,n_points=17,fused=False)
def objective(p):
    return _lejepa_loss(p,g,lambda x:ep(x@axes).mean(),0.02)
p=z.clone().requires_grad_(True);terms=objective(p);terms[0].backward()
errors=[abs(x.item()-y) for x,y in zip(terms,native)];ge=(p.grad-grad).abs().max().item()
assert max(errors)<1e-6 and ge<1e-7,(errors,ge)
print(f'views={v} batch={b} dim={d} global={g} slices={s} total={terms[0].item():.12f} abs_errors={errors} gradient_max_abs={ge:.3e}')
if compare_paper:
    assert (v,b,d,g,s)==(2,2,2,1,1)
    assert z.flatten().tolist()==[-1.,0.,-.5,0.,.5,0.,1.,0.]
    assert axes.flatten().tolist()==[1.,0.]
    # Paper v3 section 5.1 implementation, fixed directions and same coordinate mean.
    # This is a deliberately separate comparator, not a modified library function.
    pp=z.clone().requires_grad_(True)
    inv=(pp[:g].mean(0).unsqueeze(0)-pp).square().mean()
    per_view=torch.stack([ep(view@axes).mean() for view in pp]).mean()
    paper=.98*inv+.02*per_view
    paper.backward()
    assert abs(per_view.item()-1.515592014799)<1e-10
    assert abs(paper.item()-.581561840296)<1e-10
    assert abs(pp.grad.flatten()[4].item()-.386658697910)<1e-10
    print(f'paper_v3_code_same_axes_sigreg={per_view.item():.12f} total={paper.item():.12f} first_local_x_gradient={pp.grad.flatten()[4].item():.12f} library_first_local_x_gradient={p.grad.flatten()[4].item():.12f}')
for dtype in (torch.float64,torch.float32):
    z=z.to(dtype); axes=axes.to(dtype);ep=ep.to(dtype)
    for _ in range(3):p=z.clone().requires_grad_(True);objective(p)[0].backward()
    times=[]
    for _ in range(reps):
        t=time.perf_counter_ns();p=z.clone().requires_grad_(True);objective(p)[0].backward();times.append((time.perf_counter_ns()-t)/1e6)
    print(f'upstream_torch={torch.__version__} dtype={dtype} reps={reps} median_ms={statistics.median(times):.6f}')
