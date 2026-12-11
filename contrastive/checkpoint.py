import hashlib,json,os,tempfile
from pathlib import Path
import numpy as np
from .state import State

def save(path,state):
    data=state.payload();body=json.dumps(data,sort_keys=True,allow_nan=False)
    envelope={'format':'adam-v1','sha256':hashlib.sha256(body.encode()).hexdigest(),'state':data}
    path=Path(path);fd,tmp=tempfile.mkstemp(dir=path.parent,prefix=path.name+'.')
    try:
        with os.fdopen(fd,'w') as f:json.dump(envelope,f,sort_keys=True,allow_nan=False);f.flush();os.fsync(f.fileno())
        os.replace(tmp,path)
    finally:
        if os.path.exists(tmp):os.unlink(tmp)

def load(path):
    x=json.loads(Path(path).read_text());data=x['state']
    body=json.dumps(data,sort_keys=True,allow_nan=False)
    if x.get('format')!='adam-v1' or x.get('sha256')!=hashlib.sha256(body.encode()).hexdigest():raise ValueError('checkpoint integrity')
    for name in ('params','m','v'):data[name]={k:np.asarray(v,dtype=np.float64) for k,v in data[name].items()}
    if not isinstance(data['step'],int) or data['step']<0:raise ValueError('invalid checkpoint step')
    for k,p in data['params'].items():
        if any(k not in data[n] or data[n][k].shape!=p.shape for n in ('m','v')):raise ValueError('checkpoint shape mismatch')
        if any(not np.isfinite(data[n][k]).all() for n in ('params','m','v')) or np.any(data['v'][k]<0):raise ValueError('checkpoint values')
    return State(**data)
