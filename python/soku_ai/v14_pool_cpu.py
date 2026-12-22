"""Group flattened V14 observations by the final occupied token, not by count.

A bucket contains whole *observations*. Nothing on the recurrent time axis is
removed. Empty pools get the same learned empty tokens. We run one fully
masked representative through the graph to keep zero (not None) gradients
on unobserved object types and preserve the Adam state.
"""
import torch

def pool_pair(fn, objects, actions, mask, query=None):
    if mask.ndim != 2 or mask.dtype != torch.bool or mask.device.type != 'cpu':
        raise ValueError('expected a CPU [frames,slots] object mask')
    n, width = mask.shape
    if n < 128:
        return fn(objects, actions, mask, query)
    end = torch.where(mask, torch.arange(1, width + 1), 0).amax(1)
    keys = []
    prev = -1
    for cap in (0, 1, 4, 8, 16, 24, width):
        cap = min(cap, width)
        if cap <= prev:
            continue
        ids = torch.nonzero((end > prev) & (end <= cap)).flatten()
        if ids.numel():
            keys.append((cap, ids))
        prev = cap
    if len(keys) == 1 and keys[0][0]>0:
        cap = keys[0][0]
        return fn(objects[:, :cap], actions[:, :cap], mask[:, :cap], query)
    slots, left, right = [], [], []
    for cap, rows in keys:
        if cap==0:
            # The trained empty outputs do not depend on the query or
            # object payload; keep one masked row for autograd, even when
            # the entire chunk is empty. No unmasked index is discarded.
            i=rows[:1]
            a,b=fn(objects[:,:1].index_select(0,i),actions[:,:1].index_select(0,i),
                   mask[:,:1].index_select(0,i),None if query is None else query.index_select(0,i))
            slots.append(rows)
            left.append(a.expand(rows.numel(),-1))
            right.append(b.expand(rows.numel(),-1))
            continue
        # Slice first to avoid copying the discarded slots into temporary arrays.
        a, b = fn(objects[:, :cap].index_select(0, rows), actions[:, :cap].index_select(0, rows),
                  mask[:, :cap].index_select(0, rows), None if query is None else query.index_select(0, rows))
        slots.append(rows)
        left.append(a)
        right.append(b)
    order = torch.cat(slots)
    inverse = torch.empty_like(order)
    inverse[order] = torch.arange(n)
    return torch.cat(left).index_select(0, inverse), torch.cat(right).index_select(0, inverse)
