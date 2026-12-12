from dataclasses import dataclass
import hashlib,json
import numpy as np
from .towers import initialize

@dataclass
class State:
    params:dict
    m:dict
    v:dict
    step:int=0
    log_scale:float=1.0
    scale_m:float=0.
    scale_v:float=0.
    lr:float=0.001
    beta1:float=0.9
    beta2:float=0.999
    epsilon:float=1e-8
    @classmethod
    def fresh(cls,left_dim=8,right_dim=6,hidden=32,output=16,seed=21):
        p=initialize(left_dim,right_dim,hidden,output,seed)
        return cls(p,{k:np.zeros_like(v) for k,v in p.items()},{k:np.zeros_like(v) for k,v in p.items()})
    def payload(self):
        x=dict(self.__dict__)
        for name in ('params','m','v'):x[name]={k:v.tolist() for k,v in x[name].items()}
        return x
    def fingerprint(self):
        return hashlib.sha256(json.dumps(self.payload(),sort_keys=True,allow_nan=False).encode()).hexdigest()

def commit(state,gradient,scale_gradient):
    if set(gradient)!=set(state.params) or not np.isfinite(scale_gradient):raise ValueError('incomplete/nonfinite update')
    if not (0<state.lr and 0<=state.beta1<1 and 0<=state.beta2<1 and state.epsilon>0):raise ValueError('invalid optimizer settings')
    step=state.step+1;p={};m={};v={}
    for k,g in gradient.items():
        if g.shape!=state.params[k].shape or not np.isfinite(g).all():raise ValueError('bad parameter gradient')
        m[k]=state.beta1*state.m[k]+(1-state.beta1)*g
        v[k]=state.beta2*state.v[k]+(1-state.beta2)*g*g
        p[k]=state.params[k]-state.lr*(m[k]/(1-state.beta1**step))/(np.sqrt(v[k]/(1-state.beta2**step))+state.epsilon)
    sm=state.beta1*state.scale_m+(1-state.beta1)*scale_gradient
    sv=state.beta2*state.scale_v+(1-state.beta2)*scale_gradient**2
    scale=state.log_scale-state.lr*(sm/(1-state.beta1**step))/(np.sqrt(sv/(1-state.beta2**step))+state.epsilon)
    if not all(np.isfinite(a).all() for a in list(p.values())+list(m.values())+list(v.values())) or not -12<=scale<=12:
        raise ValueError('invalid candidate update')
    return State(p,m,v,step,float(scale),float(sm),float(sv),state.lr,state.beta1,state.beta2,state.epsilon)


def _adam_param(old_param, old_m, old_v, g, step, lr, beta1, beta2, epsilon):
    """One parameter's Adam candidate with the exact reference evaluation order.

    Every elementary operation matches :func:`commit` expression for expression
    (including the bias-correction divisions), so the returned arrays are
    bit-identical; intermediates are local and released when this returns,
    keeping only one parameter's worth of temporaries live at a time.
    """
    m_new = beta1 * old_m + (1 - beta1) * g
    v_new = beta2 * old_v + (1 - beta2) * g * g
    m_hat = m_new / (1 - beta1 ** step)
    v_hat = v_new / (1 - beta2 ** step)
    new_param = old_param - lr * m_hat / (np.sqrt(v_hat) + epsilon)
    if not (np.isfinite(new_param).all() and np.isfinite(m_new).all()
            and np.isfinite(v_new).all()):
        raise ValueError('invalid candidate update')
    return new_param, m_new, v_new


def commit_streaming(state, gradient, scale_gradient):
    """Memory-bounded Adam commit producing a new State without mutation.

    Parameters are processed one at a time and intermediates are released
    immediately, bounding the live optimizer working set to one parameter's
    arrays instead of all parameters' candidates at once. The input State is
    never modified; results are bit-identical to :func:`commit`.
    """
    if set(gradient) != set(state.params) or not np.isfinite(scale_gradient):
        raise ValueError('incomplete/nonfinite update')
    if not (0 < state.lr and 0 <= state.beta1 < 1
            and 0 <= state.beta2 < 1 and state.epsilon > 0):
        raise ValueError('invalid optimizer settings')
    step = state.step + 1
    p, m, v = {}, {}, {}
    for k, g in gradient.items():
        if g.shape != state.params[k].shape or not np.isfinite(g).all():
            raise ValueError('bad parameter gradient')
        p[k], m[k], v[k] = _adam_param(
            state.params[k], state.m[k], state.v[k], g, step,
            state.lr, state.beta1, state.beta2, state.epsilon)
    sm = state.beta1 * state.scale_m + (1 - state.beta1) * scale_gradient
    sv = state.beta2 * state.scale_v + (1 - state.beta2) * scale_gradient ** 2
    scale = state.log_scale - state.lr * (sm / (1 - state.beta1 ** step)) \
        / (np.sqrt(sv / (1 - state.beta2 ** step)) + state.epsilon)
    if not -12 <= scale <= 12:
        raise ValueError('invalid candidate update')
    return State(p, m, v, step, float(scale), float(sm), float(sv),
                 state.lr, state.beta1, state.beta2, state.epsilon)
