from dataclasses import dataclass
import hashlib,json
import numpy as np

@dataclass(frozen=True)
class Pair:
    occurrence: str
    left_id: str
    right_id: str
    left: tuple
    right: tuple

class Registry:
    """Own accepted occurrences. Repeated entities remain separate observations."""
    def __init__(self):
        self._pairs={}
        self._dimensions=None
    def add(self,pair):
        if not all(isinstance(x,str) and x for x in (pair.occurrence,pair.left_id,pair.right_id)):
            raise ValueError('nonempty string identities required')
        for a in (pair.left,pair.right):
            if not len(a) or not np.isfinite(np.asarray(a,dtype=float)).all():
                raise ValueError('vectors must be nonempty and finite')
        dims=(len(pair.left),len(pair.right))
        if self._dimensions is not None and dims!=self._dimensions:
            raise ValueError('incompatible feature dimensions')
        old=self._pairs.get(pair.occurrence)
        if old is not None:
            if old!=pair:raise ValueError('conflicting occurrence')
            return False
        self._pairs[pair.occurrence]=pair
        self._dimensions=dims
        return True
    def __len__(self):return len(self._pairs)
    def values(self):return tuple(self._pairs.values())
    def fingerprint(self):
        return hashlib.sha256(json.dumps([p.__dict__ for p in self.values()],sort_keys=True).encode()).hexdigest()

def synthetic(n,left_dim=8,right_dim=6,seed=21):
    rng=np.random.default_rng(seed)
    return [Pair('o%d'%i,'i%d'%i,'t%d'%i,tuple(rng.normal(size=left_dim)),tuple(rng.normal(size=right_dim))) for i in range(n)]

def read_jsonl(path):
    r=Registry()
    with open(path) as f:
        for line in f:
            if line.strip():
                x=json.loads(line);r.add(Pair(x['occurrence'],x['left_id'],x['right_id'],tuple(x['left']),tuple(x['right'])))
    return list(r.values())
