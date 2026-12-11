import numpy as np

def anchor_loss(left,right,indices,log_scale):
    """Occurrence-diagonal symmetric CE; contributions normalized by GLOBAL N.

    Returned full feature derivatives include both remote-key contributions.
    log_scale is trainable log inverse temperature (not temperature).
    """
    n=len(left);ix=np.asarray(indices,dtype=np.int64)
    if n!=len(right) or n<1 or len(np.unique(ix))!=len(ix) or np.any(ix<0) or np.any(ix>=n):
        raise ValueError('paired nonempty global feature set and unique local anchors required')
    if not np.isfinite(log_scale) or not -12<=log_scale<=12:raise ValueError('log scale outside supported range')
    if not np.isfinite(left).all() or not np.isfinite(right).all():raise ValueError('nonfinite features')
    scale=np.exp(log_scale);loss=0.;ga=np.zeros_like(left);gb=np.zeros_like(right);gs=0.
    for a,b,reverse in [(left,right,False),(right,left,True)]:
        dots=a[ix]@b.T;s=dots*scale
        peak=s.max(axis=1,keepdims=True)
        exp=np.exp(s-peak);den=exp.sum(axis=1,keepdims=True);prob=exp/den
        rows=np.arange(len(ix))
        loss+=float((np.log(den[:,0])+peak[:,0]-s[rows,ix]).sum())/(2*n)
        prob[rows,ix]-=1
        ds=prob/(2*n);gs+=float((ds*s).sum())
        anchor=ds@b*scale;keys=ds.T@a[ix]*scale
        if reverse:gb[ix]+=anchor;ga+=keys
        else:ga[ix]+=anchor;gb+=keys
    return loss,ga,gb,gs
