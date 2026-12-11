import numpy as np

def initialize(left_dim,right_dim,hidden,output,seed=21):
    if min(left_dim,right_dim,hidden,output)<1:raise ValueError('positive model dimensions required')
    rng=np.random.default_rng(seed);p={}
    for side,d in [('left',left_dim),('right',right_dim)]:
        p[side+'_w1']=rng.normal(size=(d,hidden))/np.sqrt(d)
        p[side+'_b1']=np.zeros(hidden)
        p[side+'_w2']=rng.normal(size=(hidden,output))/np.sqrt(hidden)
    return p

def encode(x,params,side):
    x=np.asarray(x,dtype=np.float64)
    if x.ndim!=2 or x.shape[1]!=params[side+'_w1'].shape[0] or not np.isfinite(x).all():
        raise ValueError('encoder input dimension or finiteness')
    h=np.tanh(x@params[side+'_w1']+params[side+'_b1'])
    z=h@params[side+'_w2']
    # Smooth norm floor is part of the public numerical model, including z=0.
    norm=np.sqrt(np.sum(z*z,axis=1,keepdims=True)+1e-12)
    y=z/norm
    if not np.isfinite(y).all():raise ValueError('nonfinite encoder output')
    return y,(x,h,y,norm)

def pullback(grad,cache,params,side):
    x,h,y,norm=cache
    dz=(grad-y*np.sum(grad*y,axis=1,keepdims=True))/norm
    dh=(dz@params[side+'_w2'].T)*(1-h*h)
    result={side+'_w2':h.T@dz,side+'_w1':x.T@dh,side+'_b1':dh.sum(axis=0)}
    if not all(np.isfinite(g).all() for g in result.values()):raise ValueError('nonfinite tower gradient')
    return result
