import numpy as np
from .numerics import dd_merge_pairs

def collect(contributions,total):
    if not contributions:raise ValueError('missing contributors')
    shape=contributions[0].shape
    if len(shape)!=2 or shape[0]!=total:raise ValueError('global feature row count differs')
    result=np.zeros(shape,dtype=np.float64)
    for g in contributions:
        if g.shape!=shape or not np.isfinite(g).all():raise ValueError('invalid feature contribution')
        result+=g
    return result

def owned(global_gradient,indices):
    ix=np.asarray(indices,dtype=np.int64)
    if len(np.unique(ix))!=len(ix) or np.any(ix<0) or np.any(ix>=len(global_gradient)):
        raise ValueError('invalid gradient ownership')
    return global_gradient[ix].copy()

def parameter_sum(pieces,params):
    out={k:np.zeros_like(v) for k,v in params.items()}
    for piece in pieces:
        if set(piece)!=set(out):raise ValueError('missing or unexpected model parameter')
        for k,g in piece.items():
            if g.shape!=out[k].shape or not np.isfinite(g).all():raise ValueError('invalid parameter gradient')
            out[k]+=g
    return out

def parameter_sum_hi(pieces, params):
    """Deterministically fold per-shard high-term parameter gradients.

    Each piece holds ordinary float64 high terms (exact quantities). They are
    treated as exact ``(value, 0)`` inputs and joined in rank order with
    double-double arithmetic. The full-batch reference is replayed over the
    identical shard layout and performs this same merge, so its result is
    bit-identical to this distributed join.
    """
    names = tuple(params.keys())
    if not pieces or any(set(piece) != set(names) for piece in pieces):
        raise ValueError('missing or unexpected model parameter')
    out = {}
    zero_pair = None
    for k in names:
        pairs = [(piece[k], np.zeros_like(piece[k])) for piece in pieces]
        hi, _ = dd_merge_pairs(pairs)
        if hi.shape != params[k].shape or not np.isfinite(hi).all():
            raise ValueError('invalid parameter gradient')
        out[k] = hi
    return out
