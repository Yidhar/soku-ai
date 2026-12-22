"""Optional CPU-only exact scan of the event-gated slow memory.

There is one row per *event number* per game in the compressed scan. A
match reset applies before the event at that frame. Reset-only frames clear
the output immediately, and still reset the next event's predecessor.
No physical frames are dropped on the fast-memory or critic paths.
"""
import torch

def event_gru(slow_in,slow_evt,h0,weight_ih,weight_hh,bias_ih,bias_hh,match_resets=None):
    t,b,d=slow_in.shape
    if slow_in.device.type!='cpu' or torch.is_autocast_enabled('cpu'):
        raise ValueError("packed V14 slow memory requires CPU FP32")
    if not t:
        return slow_in.new_zeros((0,b,h0.shape[-1]),dtype=torch.float32),h0.float()
    ev=slow_evt.reshape(t,b)>.5
    count=ev.long().cumsum(0)
    # Always run one row, even for an all-empty chunk. Adam must see zero
    # gradients (not None) on the slow GRU and upstream slow projection.
    peak=max(1,int(count[-1].max()))
    a,g=ev.nonzero(as_tuple=True)
    position=count[a,g]-1
    source=torch.zeros((peak,b),dtype=torch.long)
    source[position,g]=a
    game=torch.arange(b)
    scan=slow_in[source,game].float()
    resets=clear=None
    if match_resets is not None:
        # Event count *before* the last clear; -1 means never cleared.
        clears=torch.where(match_resets.reshape(t,b), count-ev.long(), -1).cummax(0).values
        resets=clears[source,game]==torch.arange(peak)[:,None]
        clear=clears==count
    from .neural_layers import gru_fused_segments
    seq,_=gru_fused_segments(scan,h0.float(),weight_ih.float(),weight_hh.float(),bias_ih.float(),bias_hh.float(),resets)
    out=torch.cat((h0[None].float(),seq),dim=0)[count,game]
    if clear is not None:
        out=out.masked_fill(clear[...,None],0.)
    return out,out[-1]
