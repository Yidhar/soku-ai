"""Event packing: frame values, terminal state and all derivatives must agree."""
import torch
import pytest
from soku_ai.model_v14 import slow_gru_sequence
from soku_ai.v14_sparse_cpu import event_gru

@pytest.mark.parametrize("freq",[0.,.008,.25,1.])
@pytest.mark.parametrize("clear",[False,True])
def test_sparse_matches_dense(freq,clear):
    with torch.random.fork_rng():
        torch.manual_seed(989)
        t,b,d,h=128,8,12,8
        cell=torch.nn.GRUCell(d,h)
        vals=[torch.randn(t,b,d),torch.randn(b,h),*cell.parameters()]
        vals=[x.detach().requires_grad_() for x in vals]
        ev=(torch.rand(t,b)<freq)
        ev[:,0]=False
        rr=(torch.rand(t,b)<.08) if clear else None
        if clear:
            rr[0,:]=True
            rr[17:22,2:5]=True
            rr[-1,::2]=True
        weights=torch.randn(t,b,h)
        end=torch.randn(b,h)
        def run(fn):
            x,h0,*args=vals
            y,z=fn(x,ev.unsqueeze(-1),h0,*args,match_resets=rr)
            g=torch.autograd.grad((y*weights).sum()+(z*end).sum(),vals,allow_unused=False)
            return y,z,*g
        for a,b in zip(run(slow_gru_sequence),run(event_gru)):
            torch.testing.assert_close(a,b,atol=2e-5,rtol=2e-5)
