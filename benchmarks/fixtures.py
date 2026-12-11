"""Public research workloads: data only, no task implementation."""
import numpy as np
from contrastive.pairs import Pair

def entity_graph():
    rng=np.random.default_rng(121)
    left=rng.normal(size=(512,8));right=rng.normal(size=(768,6))
    edges=[(j%512,j) for j in range(768)]+[((j*j+13)%512,(17*j+7)%768) for j in range(768)]
    return [Pair('edge%d'%k,'image%d'%i,'text%d'%j,tuple(left[i]),tuple(right[j])) for k,(i,j) in enumerate(edges)]
